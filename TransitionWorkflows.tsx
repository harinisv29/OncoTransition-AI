import { useEffect, useRef, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import { Activity, BookOpen, ClipboardList, FileText, Search, UploadCloud, type LucideIcon } from 'lucide-react'
import { Button, Chart, trajectoryLines } from './OncoWorkspace'
import { api, Waterfall, type Paper, type Prediction, type Schema } from './TransitionResearch'

type Value = string | number | null
type Source = {value:Value; original:string; source:string; page:number; passage:string; date:string|null; normalized_unit:string|null; unit?:string|null; method?:'deterministic'|'derived'|'qwen'; verification_status?:string; header_passage?:string}
type Fields = Record<string,Value>
type Sources = Record<string,Source[]>
export type AssessmentRecord = {
  id:string;reference:string;landmark:string;fictional:boolean;features:Fields;prediction:Prediction|null
  created_at?:string|null;modified_at?:string|null;verified?:boolean;documents?:string[]|null
  treatment_start?:string|null;previews?:Record<string,string>|null;sources?:Sources|null
  timeline:{date:string;label:string;detail:string}[]
}
type ExtractionSummary = {status:'review'|'empty';llm_status:'completed'|'partial'|'failed'|'disabled';matched_fields:number;warnings:string[]}
type Extracted = {extraction?:ExtractionSummary;fields:Record<string,{value:Value;sources:Source[]}>;preview:string;metadata?:Sources;upload_receipt?:string;fictional_document?:boolean}
const json = (method:string, data:unknown): RequestInit => ({method,headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})
const message = (error:unknown) => error instanceof Error ? error.message : 'Request failed.'
const percent = (value:number) => (value * 100).toFixed(1) + '%'
const horizons = [30,60,90]
const reportLink = (id:string) => '/api/transition/assessments/'+id+'/report'
const dateLabel = (value?:string|null) => value ? value.slice(0,10) : 'Unavailable'
export const searchSuggestions = ['First-line endocrine therapy','ECOG performance status','Second-line treatment initiation']

export async function readClinicalFile(file:File, landmark='', extract=true, signal?:AbortSignal, onStage?:(stage:string)=>void) {
  const kind=file.name.split('.').pop()?.toLowerCase()
  if(kind!=='pdf' && kind!=='docx') throw new Error('Choose a PDF or DOCX file.')
  const query = new URLSearchParams({kind,name:file.name,llm:String(extract)})
  if(landmark) query.set('landmark',landmark)
  if(!onStage)return api<Extracted>('extract?'+query,{method:'POST',body:file,signal})
  query.set('progress','true')
  onStage('Reading document')
  const response=await fetch('/api/transition/extract?'+query,{method:'POST',body:file,signal,cache:'no-store'})
  if(!response.ok){
    const error=await response.json().catch(()=>({}))
    throw new Error(typeof error.detail==='string'?error.detail:'Document upload failed.')
  }
  if(!response.body)throw new Error('The extraction response could not be read.')
  const reader=response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer=''
  try {
    while(true){
      const {done,value}=await reader.read()
      if(done)break
      buffer+=value
      const lines=buffer.split('\n')
      buffer=lines.pop()||''
      for(const line of lines){
        if(!line)continue
        const event=JSON.parse(line) as {type:'stage';stage:string}|{type:'error';message:string}|{type:'result';result:Extracted}
        if(event.type==='stage')onStage(event.stage)
        if(event.type==='error')throw new Error(event.message)
        if(event.type==='result')return event.result
      }
    }
    throw new Error('Extraction ended before a result was received. Retry extraction.')
  } finally {
    await reader.cancel().catch(()=>undefined)
    reader.releaseLock()
  }
}

export function Empty({icon:Icon,title,children}:{icon:LucideIcon;title:string;children?:ReactNode}) {
  return <div className="workspace-empty"><span className="onco-icon-tile"><Icon size={23}/></span><p>{title}</p>{children}</div>
}

export function Assessment({schema,editing,onSaved}:{schema:Schema;editing?:AssessmentRecord;onSaved:(record:AssessmentRecord)=>void}) {
  const [reference,setReference]=useState(editing?.reference || '')
  const [landmark,setLandmark]=useState(editing?.landmark || '')
  const [start,setStart]=useState(editing?.treatment_start || '')
  const [features,setFeatures]=useState<Fields>(editing?.features || {})
  const [documents,setDocuments]=useState(editing?.documents || [])
  const [previews,setPreviews]=useState(editing?.previews || {})
  const [sources,setSources]=useState<Sources>(editing?.sources || {})
  const [receipts,setReceipts]=useState<Record<string,string>>({})
  const [fictionalDocuments,setFictionalDocuments]=useState<Record<string,boolean>>({})
  const [confirmFictional,setConfirmFictional]=useState(false)
  const [preview,setPreview]=useState('')
  const [summaries,setSummaries]=useState<Record<string,ExtractionSummary>>({})
  const [retryable,setRetryable]=useState<string[]>([])
  const filesByName=useRef(new Map<string,File>())
  const uploadRequest=useRef<AbortController|null>(null)
  useEffect(()=>()=>uploadRequest.current?.abort(),[])
  const [confirmed,setConfirmed]=useState(false)
  const [status,setStatus]=useState('')
  const [error,setError]=useState('')
  const busy=useRef(false)
  const sourcesAtDate=(items:Source[])=>items.filter(source=>!landmark||!source.date||source.date<=landmark)
  const missing=Object.keys(schema.labels).filter(key=>features[key]==null||features[key]==='').length
  const extractedCount=Object.keys(schema.labels).filter(key=>new Set(sourcesAtDate(sources[key]||[]).map(source=>source.value)).size===1).length
  const hasFindings=Object.keys(schema.labels).some(key=>sourcesAtDate(sources[key]||[]).length>0)
  const canReview=documents.length>0&&(hasFindings||!!editing?.documents?.length)
  const eligibleFictional=!editing&&documents.length>0&&documents.every(name=>fictionalDocuments[name])
  function change(key:string,value:Value) { setFeatures(previous=>({...previous,[key]:value}));setConfirmed(false) }
  async function upload(files:FileList|File[]|null,retry=false) {
    if(!files?.length || busy.current) return
    if(!retry&&documents.length+files.length>25) { setError('An assessment can contain up to 25 documents.');return }
    busy.current=true
    setError('')
    const controller=new AbortController()
    uploadRequest.current=controller
    const failures=[]
    const failedNames=new Set(retryable)
    try {
      const nextSources={...sources}
      const nextFeatures={...features}
      const nextDocs=[...documents]
      const nextPreviews={...previews}
      const nextReceipts={...receipts}
      const nextFictionalDocuments={...fictionalDocuments}
      const nextSummaries={...summaries}
      for(const [i,file] of Array.from(files).entries()) {
        const name=Array.from(file.name).slice(0,100).join('').trim()||'Clinical document'
        if(nextDocs.includes(name)&&!retry) { failures.push(name+' is already attached.');continue }
        filesByName.current.set(name,file)
        try {
          const result=await readClinicalFile(file,'',true,controller.signal,stage=>setStatus(stage+' · '+(i+1)+' of '+files.length+' · '+name))
          if(!result.upload_receipt) throw new Error('The server could not verify this upload.')
          nextReceipts[name]=result.upload_receipt
          nextFictionalDocuments[name]=result.fictional_document===true
          if(!nextDocs.includes(name))nextDocs.push(name)
          nextPreviews[name]=result.preview
          if(result.extraction)nextSummaries[name]=result.extraction
          failedNames.delete(name)
          setPreview(name)
          const incoming:Sources={...result.metadata}
          for(const [key,field] of Object.entries(result.fields)) {
            if(field.sources.length)incoming[key]=field.sources
          }
          for(const key of new Set([...Object.keys(nextSources),...Object.keys(incoming)])) {
            const previous=nextSources[key] || []
            if(!incoming[key]&&!previous.some(item=>item.source===name))continue
            const before=new Set(sourcesAtDate(previous).map(item=>item.value))
            nextSources[key]=[...previous.filter(item=>item.source!==name),...(incoming[key]||[])]
            const values=[...new Set(sourcesAtDate(nextSources[key]).map(item=>item.value))]
            if(key in schema.labels && (nextFeatures[key]==null||nextFeatures[key]===''||before.size===1&&before.has(nextFeatures[key]))) {
              nextFeatures[key]=values.length===1?values[0]:null
            }
          }
        } catch(e) {
          if(controller.signal.aborted)return
          failedNames.add(name)
          failures.push(name+' · '+message(e))
        }
      }
      function importMetadata(key:string,value:string,set:(value:string)=>void) {
        const old=[...new Set((sources[key] || []).map(item=>item.value))]
        const current=[...new Set((nextSources[key] || []).map(item=>item.value))]
        if(!value||old.length===1&&old[0]===value)set(current.length===1?String(current[0]):'')
      }
      importMetadata('reference',reference,setReference)
      importMetadata('landmark',landmark,setLandmark)
      importMetadata('treatment_start',start,setStart)
      setSources(nextSources);setFeatures(nextFeatures);setDocuments(nextDocs);setPreviews(nextPreviews);setReceipts(nextReceipts);setConfirmed(false)
      setSummaries(nextSummaries);setRetryable([...failedNames]);setError(failures.join('\n'))
      setFictionalDocuments(nextFictionalDocuments);setConfirmFictional(false)
    } finally { uploadRequest.current=null;busy.current=false;setStatus('') }
  }
  function retry(name:string) {
    const file=filesByName.current.get(name)
    if(file)void upload([file],true)
  }
  function remove(name:string) {
    const updated={...sources}
    const values={...features}
    for(const [key,items] of Object.entries(sources)) {
      const old=[...new Set(sourcesAtDate(items).map(item=>item.value))]
      updated[key]=items.filter(item=>item.source!==name)
      const remaining=[...new Set(sourcesAtDate(updated[key]).map(item=>item.value))]
      if(key in schema.labels && (values[key]==null||old.length===1&&old[0]===values[key])) values[key]=remaining.length===1?remaining[0]:null
      if(old.length===1) {
        const replacement=remaining.length===1?String(remaining[0]):''
        if(key==='reference'&&reference===old[0])setReference(replacement)
        if(key==='landmark'&&landmark===old[0])setLandmark(replacement)
        if(key==='treatment_start'&&start===old[0])setStart(replacement)
      }
    }
    const copy={...previews}
    delete copy[name]
    setPreviews(copy);setSources(updated);setFeatures(values);setDocuments(documents.filter(doc=>doc!==name));setConfirmed(false)
    setReceipts(previous=>Object.fromEntries(Object.entries(previous).filter(([key])=>key!==name)))
    if(documents.length===1){setFeatures({});setReference('');setLandmark('');setStart('')}
    filesByName.current.delete(name)
    setFictionalDocuments(previous=>Object.fromEntries(Object.entries(previous).filter(([key])=>key!==name)))
    setConfirmFictional(false)
    setSummaries(previous=>Object.fromEntries(Object.entries(previous).filter(([key])=>key!==name)))
    setRetryable(previous=>previous.filter(key=>key!==name))
    if(preview===name)setPreview('')
  }
  function sourceReferences(key:string) {
    const evidence=sourcesAtDate(sources[key] || [])
    return <>
      {!evidence.length && <small>No information extracted from the attached documents.</small>}
      {new Set(evidence.map(source=>source.value)).size>1 && <small className="workspace-conflict">Conflicting sources. Check the source passages before confirming the value.</small>}
      {evidence.length < (sources[key]?.length || 0) && <small className="workspace-conflict">A source falls after the assessment date. Recheck the entered value.</small>}
      {evidence.length>0 && <details><summary>{evidence.length} source {evidence.length===1?'reference':'references'}</summary>{evidence.map((source,i)=><small key={i}><strong>{source.source} · page {source.page}</strong>{source.date?' · '+source.date:''}<br/>{source.header_passage&&<>{source.header_passage}<br/></>}{source.passage}{source.method&&<><br/>{source.method==='qwen'?'Qwen extraction':source.method==='derived'?'Calculated from documented values':'Rule-based extraction'}{source.unit?' · '+source.unit:''}</>}</small>)}</details>}
    </>
  }
  async function submit(event:FormEvent) {
    event.preventDefault()
    if(busy.current||!canReview)return
    busy.current=true;setError('');setStatus('Saving verified assessment')
    try {
      const id=editing?'/'+editing.id:''
      const record=await api<AssessmentRecord>('assessments'+id,json(editing?'PUT':'POST',{
        reference,landmark,features,confirmed,documents,previews,sources,upload_receipts:receipts,confirm_fictional:eligibleFictional&&confirmFictional,treatment_start:start||null,
      }))
      onSaved(record)
    } catch(e) {setError(message(e))}
    finally {busy.current=false;setStatus('')}
  }
  return <div className="workspace-stack">
      <section className="card">
        <h2>Upload Clinical Documents</h2>
        <p>Upload oncology reports, treatment records and clinical notes for AI-assisted assessment.</p>
        <label className="onco-dropzone" onDragOver={event=>event.preventDefault()} onDrop={event=>{event.preventDefault();void upload(event.dataTransfer.files)}}>
          <UploadCloud size={24}/><strong>Drop PDF or DOCX files here</strong><span>Choose files · Up to 5 MB per document</span>
          <input type="file" aria-label="Clinical documents" multiple accept=".pdf,.docx" disabled={!!status} onChange={event=>{void upload(event.target.files);event.target.value=''}}/>
        </label>
        {documents.map(name=><div key={name}>
          <div className="onco-document"><FileText size={16}/><button onClick={()=>setPreview(name)}>{name}</button><button disabled={!!status} onClick={()=>remove(name)}>Remove</button>{filesByName.current.has(name)&&<Button variant="outline" disabled={!!status} onClick={()=>retry(name)}>Retry extraction</Button>}</div>
          {summaries[name]?.warnings.map(warning=><p key={warning} className="scan-alert">{warning}</p>)}
          {summaries[name]?.status==='empty'&&<p>No supported clinical features were found in this document. Review the preview or retry extraction.</p>}
        </div>)}
        {retryable.filter(name=>!documents.includes(name)).map(name=><div className="onco-document" key={name}><span>{name}</span><Button variant="outline" disabled={!!status} onClick={()=>retry(name)}>Retry extraction</Button></div>)}
        {preview && <details className="onco-preview" open><summary>Document preview · {preview}</summary><pre>{previews[preview] || 'Preview unavailable for this saved document.'}</pre></details>}
      </section>
      {status && <p className="card" role="status">{status}…</p>}
      {error && <p className="scan-alert workspace-error" role="alert">{error}</p>}
      {canReview && <form className="card scan-form" onSubmit={submit}>
        <h2>Review and verify clinical features</h2>
        <p role="status">{confirmed?'Verified · ready to save':extractedCount?'Awaiting verification':'Review source conflicts or previously verified fields'}</p>
        <p>{extractedCount} of {Object.keys(schema.labels).length} clinical features extracted without conflicts.</p>
        <p>{missing ? missing+' supported clinical fields are blank. Leave uncertain values empty.' : 'All supported clinical fields have a value.'}</p>
        <fieldset disabled={!!status} className="workspace-fieldset">
          <div className="scan-grid">
            <label>Patient identifier<input required maxLength={60} value={reference} onChange={e=>{setReference(e.target.value);setConfirmed(false)}}/>{sourceReferences('reference')}</label>
            <label>Clinical assessment date<input required type="date" value={landmark} onChange={e=>{setLandmark(e.target.value);setConfirmed(false)}}/>{sourceReferences('landmark')}</label>
            <label>First-line treatment start date<input type="date" max={landmark||undefined} value={start} onChange={e=>{setStart(e.target.value);setConfirmed(false)}}/>{sourceReferences('treatment_start')}</label>
            {Object.entries(schema.labels).map(([key,label])=>{
              return <label key={key}>{label}{schema.units[key]?' ('+schema.units[key]+')':''}
                {schema.categories[key] ? <select value={String(features[key]??'')} onChange={e=>change(key,e.target.value||null)}><option value="">Unknown</option>{schema.categories[key].map(value=><option key={value}>{value}</option>)}</select> :
                <input type="number" step="any" value={features[key]??''} onChange={e=>change(key,e.target.value===''?null:Number(e.target.value))}/>}
                {sourceReferences(key)}
              </label>
            })}
          </div>
          <label className="scan-confirm"><input required type="checkbox" checked={confirmed} onChange={e=>setConfirmed(e.target.checked)}/>I reviewed the sources and verified the clinical features.</label>
          {eligibleFictional&&<label className="scan-confirm"><input type="checkbox" checked={confirmFictional} onChange={e=>setConfirmFictional(e.target.checked)}/>I confirm these documents describe only fictional patients. Save for synthetic research and enable prediction.</label>}
          <Button type="submit" disabled={!confirmed}>Save assessment</Button>
        </fieldset>
      </form>}
  </div>
}

export function FictionalDemonstration({onCreated}:{onCreated:(record:AssessmentRecord)=>void}) {
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  async function create() {
    setBusy(true)
    setError('')
    try { onCreated(await api<AssessmentRecord>('fictional-assessments',{method:'POST'})) }
    catch(e){setError(message(e))}
    finally{setBusy(false)}
  }
  return <section className="card">
    <h2>Fictional research demonstration</h2>
    <p>Create a fictional assessment to explore treatment analytics.</p>
    <Button variant="outline" disabled={busy} onClick={()=>void create()}>{busy?'Creating fictional assessment…':'Create fictional demonstration'}</Button>
    {error&&<p className="scan-alert" role="alert">{error}</p>}
  </section>
}

export function History({records,loading,failed,onCreate,onView,onEdit,onDelete}:{
  records:AssessmentRecord[];loading:boolean;failed:boolean;onCreate:()=>void;onView:(record:AssessmentRecord)=>void
  onEdit:(record:AssessmentRecord)=>void;onDelete:(id:string)=>void
}) {
  const [query,setQuery]=useState(''),[type,setType]=useState('all'),[sort,setSort]=useState('modified')
  const [from,setFrom]=useState(''),[to,setTo]=useState(''),[page,setPage]=useState(1)
  const [target,setTarget]=useState<AssessmentRecord>(),[deleting,setDeleting]=useState(false),[error,setError]=useState('')
  const dialog=useRef<HTMLDialogElement>(null)
  useEffect(()=>{ if(target && !dialog.current?.open)dialog.current?.showModal() },[target])
  const results=records.filter(record=>{
    const date=record.created_at?.slice(0,10) || ''
    return (record.reference+' '+record.id).toLowerCase().includes(query.trim().toLowerCase()) &&
      (type==='all'||(type==='fictional')===record.fictional) &&
      (!from||date>=from)&&(!to||!!date&&date<=to)
  }).sort((a,b)=>sort==='reference'?a.reference.localeCompare(b.reference):
    sort==='oldest'?(a.created_at||'').localeCompare(b.created_at||''):
    (b.modified_at||b.created_at||'').localeCompare(a.modified_at||a.created_at||''))
  const last=Math.max(1,Math.ceil(results.length/10)),current=Math.min(page,last)
  async function remove() {
    if(!target||deleting)return
    setDeleting(true);setError('')
    try {await api('assessments/'+target.id,{method:'DELETE'});onDelete(target.id);dialog.current?.close()}
    catch(e){setError(message(e))}
    finally{setDeleting(false)}
  }
  if(loading)return <p role="status">Loading assessments…</p>
  if(failed&&!records.length)return null
  if(!records.length)return <section className="card"><Empty icon={ClipboardList} title="No assessments yet. Create your first assessment to get started."><Button onClick={onCreate}>Create assessment</Button></Empty></section>
  return <section className="card">
    <div className="workspace-controls workspace-filters">
      <label>Search<input placeholder="Patient or assessment ID" type="search" value={query} onChange={e=>{setQuery(e.target.value);setPage(1)}}/></label>
      <label>Assessment type<select value={type} onChange={e=>{setType(e.target.value);setPage(1)}}><option value="all">All types</option><option value="clinical">Clinical</option><option value="fictional">Fictional</option></select></label>
      <label>Created from<input type="date" value={from} onChange={e=>{setFrom(e.target.value);setPage(1)}}/></label>
      <label>Created through<input type="date" min={from||undefined} value={to} onChange={e=>{setTo(e.target.value);setPage(1)}}/></label>
      <label>Sort by<select value={sort} onChange={e=>{setSort(e.target.value);setPage(1)}}><option value="modified">Last modified</option><option value="oldest">Oldest created</option><option value="reference">Patient identifier</option></select></label>
    </div>
    {results.length ? <div className="scan-table" tabIndex={0} aria-label="Scrollable assessment history"><table className="workspace-table">
      <thead><tr>{['Assessment ID','Patient ID','Created','Last modified','Type','Documents','Verification','Prediction','Actions'].map(label=><th key={label}>{label}</th>)}</tr></thead>
      <tbody>{results.slice((current-1)*10,current*10).map(record=><tr key={record.id}>
        <td><code title={record.id}>{record.id.slice(0,8)}</code></td><td><strong>{record.reference}</strong></td>
        <td>{dateLabel(record.created_at)}</td><td>{dateLabel(record.modified_at)}</td><td>{record.fictional?'Fictional':'Clinical'}</td>
        <td>{record.documents?.length??'Unavailable'}</td><td>{record.verified?'Verified':'Unavailable'}</td>
        <td>{record.fictional?(record.prediction?'Available':'Ready to run'):'Unscored'}</td>
        <td><div className="workspace-row-actions"><button onClick={()=>onView(record)}>View</button><button disabled={record.fictional} title={record.fictional?'Fictional inputs are fixed':undefined} onClick={()=>onEdit(record)}>Edit</button><a href={reportLink(record.id)}>Export</a><button onClick={()=>{setError('');setTarget(record)}}>Delete</button></div></td>
      </tr>)}</tbody>
    </table></div> : <Empty icon={Search} title="No assessments match these filters."/>}
    {results.length>0&&<div className="workspace-pagination"><span>{results.length} assessments · Page {current} of {last}</span><Button variant="outline" disabled={current===1} onClick={()=>setPage(current-1)}>Previous</Button><Button variant="outline" disabled={current===last} onClick={()=>setPage(current+1)}>Next</Button></div>}
    <dialog ref={dialog} onCancel={e=>{if(deleting)e.preventDefault()}} onClose={()=>setTarget(undefined)} aria-labelledby="delete-title">
      <h2 id="delete-title">Delete assessment?</h2><p>{target?.reference} and its saved review will be removed from this workspace.</p>
      {error&&<p className="scan-alert" role="alert">{error}</p>}
      <div className="workspace-controls"><Button variant="outline" disabled={deleting} onClick={()=>dialog.current?.close()}>Cancel</Button><Button disabled={deleting} onClick={()=>void remove()}>{deleting?'Deleting…':'Delete assessment'}</Button></div>
    </dialog>
  </section>
}

export function Analytics({records,selected,onSelect,schema,onScored,onAsk}:{
  records:AssessmentRecord[];selected:string;onSelect:(id:string)=>void;schema?:Schema;onScored:(record:AssessmentRecord)=>void;onAsk:(id:string)=>void
}) {
  const [day,setDay]=useState(90),[busy,setBusy]=useState(false),[error,setError]=useState('')
  const record=records.find(item=>item.id===selected)
  const prediction=record?.fictional?record.prediction:null
  const missing=Object.entries(record?.features||{}).filter(([,value])=>value==null).map(([key])=>schema?.labels[key]||key)
  async function score() {
    if(!record||!record.fictional||busy)return
    setBusy(true);setError('')
    try {onScored(await api<AssessmentRecord>('assessments/'+record.id+'/prediction',{method:'POST'}))}
    catch(e){setError(message(e))}
    finally{setBusy(false)}
  }
  const timeline=record?.timeline.length?record.timeline:record?[
    ...(record.treatment_start?[{date:record.treatment_start,label:'First-line treatment started',detail:String(record.features.regimen??'')}]:[]),
    {date:record.landmark,label:'Clinical assessment',detail:''},
  ]:[]
  return <div className="workspace-stack">
    <section className="card workspace-controls">
      <label>Saved assessment<select disabled={busy} value={selected} onChange={e=>{onSelect(e.target.value);setDay(90);setError('')}}><option value="">Select an assessment</option>
        {records.map(item=><option value={item.id} key={item.id}>{item.reference} · {item.fictional?'Fictional':'Clinical'} · {item.id.slice(0,8)}</option>)}
      </select></label>
      {record&&<><Button variant="outline" asChild><a href={reportLink(record.id)}>Download PDF report</a></Button><Button variant="outline" onClick={()=>onAsk(record.id)}>Ask AI</Button></>}
    </section>
    {!record ? <section className="card"><Empty icon={Activity} title="Select an assessment to explore treatment analytics."/></section> : <>
      {record.fictional&&<section className="card">
        <h2>Synthetic research output</h2>
        <p>The FT-Transformer was trained and evaluated on synthetic data and is not clinically validated.</p>
        {!prediction&&<Button disabled={busy||!record.verified} onClick={()=>void score()}>{busy?'Calculating prediction and SHAP…':'Generate Prediction'}</Button>}
        {error&&<p role="alert" className="scan-alert">{error}</p>}
      </section>}
      <section className="card"><h2>Patient summary</h2><p>{record.reference} · {record.fictional?'Fictional research assessment':'Clinical assessment · unscored'} · {record.landmark}</p>
        <dl className="scan-data">{Object.entries(record.features).filter(([,value])=>value!=null).map(([key,value])=><div key={key}><dt>{schema?.labels[key]||key}{schema?.units[key]?' ('+schema.units[key]+')':''}</dt><dd>{value}</dd></div>)}</dl>
        {record.documents?.length ? <details><summary>{record.documents.length} uploaded documents</summary>{record.documents.map(name=><details className="onco-preview" key={name}><summary>{name}</summary><pre>{record.previews?.[name]||'Preview unavailable.'}</pre></details>)}</details> : null}
      </section>
      <section className="card"><h2>Current treatment</h2><dl className="scan-data">
        <div><dt>First-line regimen class</dt><dd>{record.features.regimen??'Undocumented'}</dd></div>
        <div><dt>Treatment started</dt><dd>{record.treatment_start??'Undocumented'}</dd></div>
        <div><dt>Duration at assessment</dt><dd>{record.features.line_days==null?'Undocumented':record.features.line_days+' days'}</dd></div>
      </dl>{!!record.sources?.regimen?.length&&<details><summary>Treatment source passages</summary>{record.sources.regimen.map((source,i)=><p key={i}><strong>{source.source} · page {source.page}</strong><br/>{source.passage}</p>)}</details>}{record.fictional&&missing.length>0&&<p>Missing inputs use the original model’s missing-value encoding. Undocumented fields include {missing.join(', ')}.</p>}</section>
      {prediction&&<>
        <section className="card"><h2>Second-line initiation probability</h2><p>The endpoint is initiation of second-line systemic treatment. Treatment failure is a different clinical outcome.</p>
          <div className="scan-metrics">{horizons.map(horizon=><section key={horizon}><small>{horizon} days</small><strong>{percent(prediction.curve[horizon/10-1][0])}</strong></section>)}</div>
          <div className="scan-horizons" aria-label="Prediction horizon">{horizons.map(horizon=><button key={horizon} aria-pressed={day===horizon} onClick={()=>setDay(horizon)}>{horizon} days</button>)}</div>
          <p>By day {day} · Competing mortality {percent(prediction.curve[day/10-1][1])} · Event-free {percent(prediction.curve[day/10-1][2])}</p>
          <Chart label="Competing-risk cumulative incidence and event-free probability" active={day/90} lines={trajectoryLines(prediction.curve)}/>
        </section>
        <section className="card"><h2>SHAP feature contributions</h2><p>Contributions describe associations with the fictional day-90 model estimate.</p>
          <Waterfall shap={prediction.shap} labels={schema?.labels||{}}/>
          <div className="workspace-contributions">{[...prediction.shap.contributions].sort((a,b)=>Math.abs(b.shap)-Math.abs(a.shap)).map(row=><div key={row.feature}>
            <span>{schema?.labels[row.feature]||row.feature} · {row.value??'Unknown'}</span><strong className={row.shap>=0?'positive':'negative'}>{row.shap>=0?'+':''}{(row.shap*100).toFixed(2)} pp</strong>
          </div>)}</div>
        </section>
        <section className="card"><h2>Grounded explanation</h2><p>{prediction.explanation.mode}</p><p>{prediction.explanation.summary}</p><p>{prediction.explanation.limits}</p></section>
        <section className="card"><h2>Supporting literature</h2><EvidenceCards papers={prediction.explanation.evidence}/></section>
      </>}
      <section className="card"><h2>Clinical timeline</h2><ol className="workspace-timeline">{timeline.map((event,i)=><li key={i}><time>{event.date}</time><strong>{event.label}</strong>{event.detail&&<p>{event.detail}</p>}</li>)}</ol></section>
    </>}
  </div>
}

export function EvidenceCards({papers,onAsk}:{papers:Paper[];onAsk?:(paper:Paper)=>void}) {
  const [notice,setNotice]=useState('')
  async function copy(paper:Paper) {
    try {await navigator.clipboard.writeText(paper.authors+' ('+paper.year+'). '+paper.title+'. DOI: '+paper.doi);setNotice('Citation copied.')}
    catch{setNotice('Clipboard access is unavailable.')}
  }
  return <div className="workspace-evidence">
    {papers.map((paper,i)=><article className="card" key={paper.id}>
      <h3>{i+1}. {paper.title}</h3><p>{paper.authors} · {paper.year}</p>
      {paper.doi&&<a href={paper.url} target="_blank" rel="noreferrer">{paper.doi}</a>}
      <details><summary>Evidence passage and study details</summary><p>{paper.passage}</p><small>{paper.section} · {paper.limits}</small></details>
      <div className="workspace-controls"><Button variant="outline" onClick={()=>void copy(paper)}>Copy citation</Button>{onAsk&&<Button variant="outline" onClick={()=>onAsk(paper)}>Ask AI about this evidence</Button>}</div>
    </article>)}
    {!papers.length&&<p>No matching evidence was found in the local knowledge base.</p>}
    {notice&&<small role="status">{notice}</small>}
  </div>
}

export function Literature({onAsk}:{onAsk:(paper:Paper)=>void}) {
  const [query,setQuery]=useState(''),[papers,setPapers]=useState<Paper[]>(),[busy,setBusy]=useState(false),[error,setError]=useState(''),[searched,setSearched]=useState('')
  async function search(value:string) {
    if(!value.trim()||busy)return
    setQuery(value);setBusy(true);setError('');setPapers(undefined)
    try {const result=await api<{papers:Paper[]}>('literature?q='+encodeURIComponent(value.trim()));setPapers(result.papers);setSearched(value.trim())}
    catch(e){setError(message(e))}
    finally{setBusy(false)}
  }
  return <div className="workspace-stack">
    <section className="card"><h2>Search the evidence library</h2>
      <form className="workspace-search" onSubmit={e=>{e.preventDefault();void search(query)}}><input type="search" aria-label="Search oncology literature" placeholder="Search oncology literature, treatment transitions and clinical evidence..." value={query} onChange={e=>setQuery(e.target.value)}/><Button disabled={busy||!query.trim()} type="submit"><Search size={17}/> Search</Button></form>
      <div className="workspace-controls">{searchSuggestions.map(text=><Button key={text} variant="outline" disabled={busy} onClick={()=>void search(text)}>{text}</Button>)}</div>
    </section>
    {busy&&<p role="status">Searching the local evidence library…</p>}
    {error&&<p className="scan-alert" role="alert">{error}</p>}
    {papers ? <><h2>Evidence for “{searched}”</h2><EvidenceCards papers={papers} onAsk={onAsk}/></> : !busy&&!error&&<section className="card"><Empty icon={BookOpen} title="Search for a topic to explore published evidence."/></section>}
  </div>
}
