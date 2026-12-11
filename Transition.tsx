import { useEffect, useState } from 'react'
import { Activity, ArrowRight, BookOpen, Bot, ClipboardList, ClipboardPlus, FileText, HeartPulse, Home, Settings, ShieldCheck } from 'lucide-react'
import { MotionConfig, motion } from 'framer-motion'
import { Button } from './OncoWorkspace'
import { api, Research, settingsPages } from './TransitionResearch'
import type { Paper, Schema } from './TransitionResearch'
import { Assessment, History, Analytics, Literature, Empty, FictionalDemonstration, type AssessmentRecord } from './TransitionWorkflows'
import Chat from './TransitionChat'

const primary = [
  { page: 'Home', icon: Home },
  { page: 'New Assessment', icon: ClipboardPlus },
  { page: 'Assessments', icon: ClipboardList },
  { page: 'AI Assistant', icon: Bot },
  { page: 'Treatment Analytics', icon: Activity },
  { page: 'Literature Explorer', icon: BookOpen },
]
const assessmentEmpty = 'No assessments yet. Create your first assessment to get started.'
const slug = (page: string) => page.toLowerCase().replaceAll(' ', '-')
const routes = [...primary.map(item => item.page), 'Settings', ...settingsPages]
const readRoute = () => routes.find(page => slug(page) === window.location.hash.slice(1)) || 'Home'

export default function Transition() {
  const [page, setPage] = useState(readRoute)
  const [schema, setSchema] = useState<Schema>()
  const [records, setRecords] = useState<AssessmentRecord[]>([])
  const [selected, setSelected] = useState('')
  const [edit, setEdit] = useState<AssessmentRecord>()
  const [draft, setDraft] = useState(0)
  const [paper, setPaper] = useState<Paper>()
  const [chatAssessment, setChatAssessment] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)
  const refresh = async () => setRecords(await api<AssessmentRecord[]>('assessments'))
  useEffect(() => {
    const onHash = () => setPage(readRoute())
    window.addEventListener('hashchange', onHash)
    void Promise.all([api<Schema>('schema').then(setSchema), refresh()]).catch(e => setError(e.message)).finally(() => setLoading(false))
    return () => window.removeEventListener('hashchange', onHash)
  }, [])
  function navigate(next: string) {
    if (next === 'Treatment Analytics') setSelected('')
    if (next === 'AI Assistant') { setPaper(undefined); setChatAssessment('') }
    if (next === 'New Assessment') { setEdit(undefined); setDraft(value => value + 1) }
    window.location.hash = slug(next)
    setPage(next)
  }
  function show(record: AssessmentRecord) {
    navigate('Treatment Analytics')
    setSelected(record.id)
  }
  function ask(evidence?: Paper, id = '') {
    navigate('AI Assistant')
    setPaper(evidence)
    setChatAssessment(id)
  }
  function saved(record: AssessmentRecord) {
    setRecords(previous => [record, ...previous.filter(item => item.id !== record.id)])
    show(record)
  }
  const recent = [...records].sort((a,b) => (b.modified_at || b.created_at || '').localeCompare(a.modified_at || a.created_at || '')).slice(0,4)
  const settings = page === 'Settings' || settingsPages.includes(page)
  return <MotionConfig reducedMotion="user"><div className="onco-shell workspace-shell">
    <aside className="onco-rail">
      <button className="onco-mark" aria-label="OncoTransition home" onClick={() => navigate('Home')}><HeartPulse size={23}/></button>
      <nav aria-label="Workspace shortcuts">{primary.slice(1).map(({page: target, icon: Icon}) => <button key={target} title={target} aria-label={target} aria-current={page === target ? 'page' : undefined} className={page === target ? 'active' : ''} onClick={() => navigate(target)}><Icon size={20}/></button>)}</nav>
      <button title="Settings" aria-label="Settings" className={settings ? 'onco-rail-status active' : 'onco-rail-status'} onClick={() => navigate('Settings')}><Settings size={20}/></button>
    </aside>
    <main className="scan-main onco-main">
      <header className="onco-top">
        <span className="onco-wordmark">OncoTransition <b>AI</b></span>
        <nav aria-label="Primary navigation">{primary.map(({page: target}) => <button key={target} aria-current={page === target ? 'page' : undefined} onClick={() => navigate(target)}><span>{target}</span></button>)}</nav>
        <span className="workspace-mode" title="Trained and evaluated on synthetic data. No clinical validation."><ShieldCheck size={15}/> Synthetic research mode</span>
      </header>
      <motion.div key={page} className="onco-page workspace-page" initial={{opacity:0,y:5}} animate={{opacity:1,y:0}} transition={{duration:.18}}>
        {page !== 'Home' && <div className="workspace-heading"><h1>{page}</h1>{page === 'Assessments' && <Button onClick={() => navigate('New Assessment')}><ClipboardPlus size={17}/> Create assessment</Button>}</div>}
        {error && <p role="alert" className="scan-alert">{error}</p>}
        {page === 'Home' && <>
          <section className="workspace-hero">
            <div><h1>Oncology Intelligence Workspace</h1><p>Review clinical documents, explore treatment transitions and access AI-powered evidence.</p></div>
          </section>
          <div className="workspace-tools">
            <section className="card workspace-tool workspace-tool-primary">
              <span className="onco-icon-tile"><ClipboardPlus size={22}/></span>
              <h2>New Assessment</h2><p>Upload clinical documents, review extracted information and save a verified assessment.</p>
              <Button onClick={() => navigate('New Assessment')}>Create assessment <ArrowRight size={16}/></Button>
            </section>
            {[
              {title:'AI Assistant',icon:Bot,text:'Review documents, interpret fictional predictions and explore evidence with local AI.'},
              {title:'Treatment Analytics',icon:Activity,text:'Explore verified clinical features and model results for eligible fictional cases.'},
              {title:'Literature Explorer',icon:BookOpen,text:'Search oncology literature and open the passages behind each citation.'},
            ].map(({title,icon:Icon,text}) => <button key={title} className="card workspace-tool" onClick={() => navigate(title)}>
              <span className="onco-icon-tile"><Icon size={22}/></span><h2>{title}</h2><p>{text}</p><ArrowRight size={17} className="workspace-tool-arrow"/>
            </button>)}
          </div>
          <section className="card workspace-recent">
            <div className="workspace-heading"><h2>Recent Assessments</h2><Button variant="ghost" onClick={() => navigate('Assessments')}>View all <ArrowRight size={15}/></Button></div>
            {loading ? <p role="status">Loading assessments…</p> : recent.length ? recent.map(record => <button className="workspace-recent-row" key={record.id} onClick={() => show(record)}>
              <FileText size={18}/><strong>{record.reference}</strong><span>{record.fictional?'Fictional':'Clinical'} · {record.landmark}</span><ArrowRight size={15}/>
            </button>) : !error && <Empty icon={ClipboardList} title={assessmentEmpty}/>}
          </section>
        </>}
        {page === 'New Assessment' && (schema ? <Assessment key={draft} schema={schema} editing={edit} onSaved={saved}/> : !error && <p role="status">Loading clinical fields…</p>)}
        {page === 'Assessments' && <><History records={records} loading={loading} failed={!!error} onCreate={() => navigate('New Assessment')} onView={show} onEdit={record => { navigate('New Assessment'); setEdit(record) }} onDelete={id => setRecords(previous => previous.filter(record => record.id !== id))}/><FictionalDemonstration onCreated={saved}/></>}
        {page === 'Treatment Analytics' && <Analytics records={records} selected={selected} onSelect={setSelected} schema={schema} onScored={saved} onAsk={id => ask(undefined,id)}/>}
        {page === 'AI Assistant' && <Chat records={records} paper={paper} assessment={chatAssessment}/>}
        {page === 'Literature Explorer' && <Literature onAsk={ask}/>}
        {settings && <>
          <nav className="workspace-settings" aria-label="Settings navigation">{settingsPages.map(target => <Button key={target} variant={(page === target || page === 'Settings' && target === 'Model Information') ? 'default' : 'outline'} onClick={() => navigate(target)}>{target}</Button>)}</nav>
          <Research tab={page === 'Settings' ? 'Model Information' : page} schema={schema}/>
        </>}
      </motion.div>
      <footer className="transition-footer">The model was trained and evaluated on synthetic data and is not clinically validated. Clinical assessments remain unscored.</footer>
    </main>
  </div></MotionConfig>
}
