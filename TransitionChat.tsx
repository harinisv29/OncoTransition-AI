import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Bot, Paperclip, Plus, Send, Square, Trash2, X } from 'lucide-react'
import { Button } from './OncoWorkspace'
import { api, type Paper } from './TransitionResearch'
import { EvidenceCards, readClinicalFile, type AssessmentRecord } from './TransitionWorkflows'

type Message={role:'user'|'assistant';text:string;attachments?:string[];evidence?:Paper[];mode?:string}
type Thread={id:string;title:string;modified_at:string}
type Conversation=Thread&{messages:Message[];assessment_id:string|null}
type Event={type:'status'|'delta'|'error'|'notice';text:string}|{type:'done';conversation:Conversation}
const suggestions=[
  'Summarize my uploaded clinical documents.',
  'Explain the selected fictional treatment transition prediction.',
  "Which features influenced the model's prediction?",
  'Explain the SHAP contributions.',
  'Find relevant medical literature.',
  'Explain the limitations of this assessment.',
]
const errorText=(error:unknown)=>error instanceof Error?error.message:'The request failed.'

export default function Chat({records,paper,assessment}:{records:AssessmentRecord[];paper?:Paper;assessment:string}) {
  const [threads,setThreads]=useState<Thread[]>([])
  const [conversation,setConversation]=useState<Conversation>()
  const [context,setContext]=useState(assessment)
  const [query,setQuery]=useState(paper?'What does this evidence say about '+paper.title+'?':'')
  const [attachments,setAttachments]=useState<Record<string,string>>({})
  const [evidence,setEvidence]=useState(paper)
  const [pending,setPending]=useState('')
  const [working,setWorking]=useState('')
  const [partial,setPartial]=useState('')
  const [error,setError]=useState('')
  const [notice,setNotice]=useState('')
  const [retrySend,setRetrySend]=useState(false)
  const controller=useRef<AbortController|null>(null)
  const bottom=useRef<HTMLDivElement>(null)
  const busy=!!working
  useEffect(()=>{
    const abort=new AbortController()
    void api<Thread[]>('conversations',{signal:abort.signal}).then(setThreads).catch(e=>{if(!abort.signal.aborted)setError(errorText(e))})
    return()=>{abort.abort();controller.current?.abort()}
  },[])
  useEffect(()=>{bottom.current?.scrollIntoView({block:'nearest'})},[conversation,partial,pending])
  function reset() {
    setConversation(undefined);setContext('');setQuery('');setAttachments({});setEvidence(undefined);setError('');setNotice('');setRetrySend(false)
  }
  async function open(id:string) {
    setWorking('Opening conversation');setError('');setNotice('');setRetrySend(false)
    try {
      const item=await api<Conversation>('conversations/'+id)
      setConversation(item);setContext(item.assessment_id||'');setQuery('');setAttachments({});setEvidence(undefined)
    } catch(e){setError(errorText(e))}
    finally{setWorking('')}
  }
  async function attach(files:FileList|null) {
    if(!files?.length||busy)return
    const next={...attachments}
    const failures=[]
    setWorking('Reading attachments locally');setError('')
    const abort=new AbortController()
    controller.current=abort
    try {
      for(const file of Array.from(files)) {
        const name=file.name.slice(0,120)
        if(!(name in next)&&Object.keys(next).length>=5) {failures.push('Attach up to five documents per message.');break}
        try { next[name]=(await readClinicalFile(file,'',false,abort.signal)).preview }
        catch(e){if(abort.signal.aborted)return;failures.push(name+' · '+errorText(e))}
      }
      setAttachments(next);setError(failures.join('\n'))
    } finally {controller.current=null;setWorking('')}
  }
  async function send(event:FormEvent) {
    event.preventDefault()
    const question=query.trim()
    if(!question||busy||controller.current)return
    const abort=new AbortController()
    controller.current=abort
    setWorking('Connecting to local assistant');setError('');setNotice('');setRetrySend(false);setPending(question);setPartial('')
    try {
      const item=conversation||await api<Conversation>('conversations',{method:'POST',signal:abort.signal})
      setConversation(item)
      setThreads(previous=>previous.some(thread=>thread.id===item.id)?previous:[item,...previous])
      const response=await fetch('/api/transition/conversations/'+item.id+'/turns',{
        method:'POST',headers:{'Content-Type':'application/json'},signal:abort.signal,
        body:JSON.stringify({question,assessment_id:context||null,attachments,paper_id:evidence?.id||null}),
      })
      if(!response.ok) {
        const body=await response.json().catch(()=>({}))
        throw new Error(typeof body.detail==='string'?body.detail:'The local assistant request failed.')
      }
      if(!response.body)throw new Error('The local assistant stream is unavailable.')
      const reader=response.body.pipeThrough(new TextDecoderStream()).getReader()
      let buffer='',finished=false
      try {
        while(!finished) {
          const {done,value}=await reader.read()
          if(done)break
          buffer+=value
          const rows=buffer.split('\n')
          buffer=rows.pop()||''
          for(const row of rows) {
            if(!row)continue
            let value:Event
            try {value=JSON.parse(row) as Event}
            catch {throw new Error('The local assistant returned an invalid stream event. Retry the message.')}
            if(value.type==='notice')setNotice(value.text)
            if(value.type==='error')throw new Error(value.text)
            if(value.type==='status')setWorking(value.text)
            if(value.type==='delta')setPartial(previous=>previous+value.text)
            if(value.type==='done') {
              const updated=value.conversation
              setConversation(updated);setThreads(previous=>[updated,...previous.filter(thread=>thread.id!==updated.id)])
              setPending('');setPartial('');setQuery('');setAttachments({});finished=true
              break
            }
          }
        }
        if(!finished)throw new Error('The response ended before the conversation could be saved.')
      } finally{await reader.cancel().catch(()=>undefined);reader.releaseLock()}
    } catch(e){if(!abort.signal.aborted){setError(errorText(e));setRetrySend(true)}}
    finally{controller.current=null;setWorking('');setPending('');setPartial('')}
  }
  async function remove() {
    if(!conversation||!window.confirm('Delete this local conversation?'))return
    const id=conversation.id
    setWorking('Deleting conversation');setError('')
    try{await api('conversations/'+id,{method:'DELETE'});setThreads(previous=>previous.filter(item=>item.id!==id));reset()}
    catch(e){setError(errorText(e))}
    finally{setWorking('')}
  }
  return <div className="workspace-chat card">
    <aside className="workspace-chat-sidebar">
      <Button disabled={busy} onClick={reset}><Plus size={17}/> New conversation</Button>
      <h2>Conversation history</h2>
      {threads.length ? threads.map(thread=><button key={thread.id} className="workspace-thread" aria-current={conversation?.id===thread.id?'true':undefined} disabled={busy} onClick={()=>void open(thread.id)}>{thread.title}</button>) : <p>No saved conversations.</p>}
    </aside>
    <section className="workspace-chat-main">
      <div className="workspace-chat-toolbar">
        <label>Assessment context<select value={context} disabled={busy} onChange={e=>setContext(e.target.value)}>
          <option value="">No assessment selected</option>
          {context&&!records.some(record=>record.id===context)&&<option value={context} disabled>Assessment unavailable</option>}
          {records.map(record=><option key={record.id} value={record.id}>{record.reference} · {record.fictional?'Fictional':'Clinical'}</option>)}
        </select></label>
        {conversation&&<Button variant="ghost" aria-label="Delete conversation" disabled={busy} onClick={()=>void remove()}><Trash2 size={17}/></Button>}
      </div>
      <div className="workspace-messages" role="log" aria-label="Conversation">
        {!conversation?.messages.length&&!pending&&<div className="workspace-chat-empty">
          <span className="onco-icon-tile"><Bot size={26}/></span><h2>How can I help with your oncology assessment?</h2>
          <div className="workspace-suggestions">{suggestions.map(text=><Button variant="outline" disabled={busy} key={text} onClick={()=>setQuery(text)}>{text}</Button>)}</div>
        </div>}
        {conversation?.messages.map((entry,i)=><article key={i} className={'workspace-message '+entry.role}>
          <strong>{entry.role==='user'?'You':'Onco AI'}</strong><p>{entry.text}</p>
          {entry.mode&&<small>{entry.mode}</small>}
          {!!entry.attachments?.length&&<small>{entry.attachments.join(' · ')}</small>}
          {!!entry.evidence?.length&&<details><summary>{entry.evidence.length} evidence citations</summary><EvidenceCards papers={entry.evidence}/></details>}
        </article>)}
        {pending&&<article className="workspace-message user"><strong>You</strong><p>{pending}</p></article>}
        {partial&&<article className="workspace-message assistant"><strong>Onco AI</strong><p>{partial}</p></article>}
        <div ref={bottom}/>
      </div>
      <form className="workspace-composer" onSubmit={send}>
        {error&&<div className="scan-alert"><p role="alert" className="workspace-error">{error}</p>{retrySend&&<Button variant="outline" type="submit" disabled={busy||!query.trim()}>Retry message</Button>}</div>}
        {notice&&<p role="status">{notice}</p>}
        {working&&<p role="status" className="workspace-chat-status"><span/>{working}…</p>}
        <div className="workspace-attachments">
          {evidence&&<span>{evidence.title}<button type="button" disabled={busy} aria-label="Remove evidence context" onClick={()=>setEvidence(undefined)}><X size={14}/></button></span>}
          {Object.keys(attachments).map(name=><span key={name}>{name}<button type="button" disabled={busy} aria-label={'Remove '+name} onClick={()=>setAttachments(previous=>Object.fromEntries(Object.entries(previous).filter(([key])=>key!==name)))}><X size={14}/></button></span>)}
        </div>
        <div className="workspace-compose-box">
          <textarea aria-label="Message" placeholder="Ask about an assessment or the evidence…" rows={2} maxLength={2000} value={query} disabled={busy} onChange={e=>setQuery(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing){e.preventDefault();e.currentTarget.form?.requestSubmit()}}}/>
          <label className="workspace-attach" title="Attach clinical documents"><Paperclip size={19}/><input aria-label="Attach clinical documents" type="file" accept=".pdf,.docx" multiple disabled={busy} onChange={e=>{void attach(e.target.files);e.target.value=''}}/></label>
          {pending ? <Button type="button" aria-label="Stop generation" onClick={()=>controller.current?.abort()}><Square size={17}/></Button> :
            <Button type="submit" aria-label="Send message" disabled={busy||!query.trim()}><Send size={17}/></Button>}
        </div>
      </form>
    </section>
  </div>
}
