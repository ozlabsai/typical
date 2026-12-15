import { useState, useCallback } from 'react'
import { createRoot } from 'react-dom/client'
import { CheckCircle2, CircleAlert, ClipboardList, Flame, Library, MapPin, Radio, RotateCcw, SkipForward, Send, Workflow } from 'lucide-react'
import { Stage, Badge, Card, Collapse, Connector, Row, useReducedMotion, type Act } from '../kit'
import cases from './cases.json'
import './pace.css'

type Case = keyof typeof cases.history
type Model = keyof typeof cases
const stories: Record<Case, [string, string]> = {
  '90:0,2:3': ['Firefighters arrive', 'The crew responds to the fire. Their arrival adds a new stage to the same incident.'],
  '90:0:2': ['Telegram repeat', 'Telegram repeats the original report. It adds no new development.'],
  '90:0,2,3:4': ['Lecture canceled', 'The cancellation is a consequence of the fire. It belongs to the same scenario as a separate event.'],
  '90:0:1': ['Lift breaks down', 'The technician attributes the fault to wear. Sharing an address does not link the two events.'],
  '100:0,3:4': ['Library · named fault', 'The first report identifies the compressor. A replacement arrived, but nobody confirmed a repair.'],
  '100:2,3:4': ['Library · unclear fault', 'No earlier report identifies the device. There is too little evidence to link or separate these reports.'],
}
const icons = { internal: ClipboardList, operational: Radio, telegram: Send }
const percent = (p: number) => p > 0.999 ? '>99.9%' : (p * 100).toFixed(1) + '%'
const start = { step: 0 }
function App() {
  const [playing, setPlaying] = useState(true)
  const script = useCallback(async (a: Act<typeof start>) => {
    setPlaying(true)
    for (const [i, beat] of ['incoming', 'compare', 'decision', 'review'].entries()) {
      await a.wait([1850, 2200, 950, 1750][i])
      a.mark(beat)
      a.put({ step: i + 1 })
    }
    setPlaying(false)
  }, [])
  const [scene, select] = useState<Case>('90:0,2:3')
  const [model, choose] = useState<Model>('history')
  const [run, replay] = useState(1)
  const canSkip = run !== 0 && playing
  const reduced = useReducedMotion()
  const library = scene.startsWith('100:')
  const Place = library ? Library : Flame
  const reports = cases.history[scene].reports.slice(model === 'pairs' ? -2 : 0)
  const decisions = cases[model][scene].decisions
  const misses = decisions.filter(d => d.answer !== d.expected).length
  const note = library && model === 'pairs'
    ? 'The previous report only says the case was referred. The pair lacks enough context to decide.'
    : stories[scene][1]
  const Status = !misses ? CheckCircle2 : CircleAlert

  return <main>
    <header>
      <h1>Incident continuity</h1>
      <span>Decision Factory · Synthetic replay</span>
    </header>
    <nav aria-label="Replay controls">
      <select aria-label="Example" value={scene} onChange={e => { select(e.target.value as Case); replay(0) }}>
        {Object.entries(stories).map(([id, [name]]) => <option key={id} value={id}>{name}</option>)}
      </select>
      <div role="group" aria-label="Model and context">
        {(['history', 'pairs'] as const).map(m => <button key={m} aria-pressed={m === model}
          onClick={() => { choose(m); replay(0) }}>{m === 'history' ? 'History' : 'Pair'}</button>)}
      </div>
      {!reduced && <button className="again" onClick={() => replay(canSkip ? 0 : run + 1)}>
        {canSkip ? <><SkipForward size={15}/>Skip</> : <><RotateCcw size={15}/>Replay</>}
      </button>}
    </nav>
    <Stage key={scene + model + run} width={844} height={452} compact={{ below: 655, width: 358, height: 752 }}
      play="once" initial={start} poster={{step: 4}} script={run ? script : undefined}
      className="incident" fidelity="realistic" accent="#dc5427">
      {({step}, rect, layout) => {
        const phone = layout === 'compact'
        const row = rect('new')
        const card = rect('decision')
        return <>
          <div className="paper"/>
          <div className="composition" data-aside={step >= 2}>
            <Card className="timeline" gap={0} pad="large">
              <div className="place"><Place size={18}/>{library ? 'Reading room fault' : 'Oren Hall fire'}</div>
              <div className="address"><MapPin size={14}/><span dir="rtl" lang="he">{reports[0][2]}</span></div>
              {reports.map(([source, time, , body], i) => {
                const Icon = icons[source as keyof typeof icons]
                const incoming = i === reports.length - 1
                const report = <Row key={time} pad={10} lead={<Icon size={16}/>}
                  className={incoming ? 'incoming' : 'previous'}
                  aria-hidden={incoming && !step}
                  data-target={incoming ? 'new' : undefined}
                  title={<span className="source">{source}{incoming && <Badge tone="accent">New</Badge>}</span>}
                  meta={time.slice(11, 16)} subtitle={<span lang="he" dir="rtl">{body}</span>}/>
                return incoming ? <Collapse key={time} open={step >= 1} reveal="drop" from="below">{report}</Collapse> : report
              })}
            </Card>
            <div className="result reveal" data-in={step >= 2} aria-hidden={step < 2}>
              <Card data-target="decision" className="prediction" pad="large" gap={0}>
                <div className="model"><Workflow size={16}/>{model === 'pairs' ? 'Pair' : 'History'} model</div>
                <div className="verdict">{decisions[0].answer}</div>
                {decisions.map(({answer, score, expected}, i) =>
                  <Row key={i} pad={8} className="score reveal" data-in={step >= 3} aria-hidden={step < 3}
                    style={{transitionDelay: i * 110 + 'ms'}}
                    title={i === 0 ? 'Continuity' : <><span className="axis">{i === 1 ? 'Update' : 'Scope'}</span>{answer}</>} meta={percent(score)}
                    subtitle={answer !== expected ? 'Expected · ' + expected : undefined}/>)}
              </Card>
              <div className="review reveal" role="status" data-in={step >= 4} aria-hidden={step < 4}>
                <div className="check" data-match={!misses}><Status size={16}/>
                  {!misses ? 'Matches all three labels' : `Model missed ${misses} of 3 labels`}</div>
                {note}
              </div>
            </div>
          </div>
          {row.width > 0 && card.width > 0 && <Connector show={step >= 3} dots="both"
            from={{x: phone ? row.x : row.x + row.width, y: row.y + row.height/2}}
            to={{x: card.x, y: card.y + (phone ? 28 : card.height/2)}}
            route={phone ? 'v' : 'step'}/>}
        </>
      }}
    </Stage>
    <footer>Recorded model scores · {model === 'history' ? 'All reports shown' : 'Last report + incoming only'} · Fictional data</footer>
  </main>
}

createRoot(document.getElementById('root')!).render(<App/>)
