import { createRoot } from 'react-dom/client'
import { useState, useEffect, useMemo } from 'react'
import { MotionConfig } from 'motion/react'
import {
  ArrowCounterClockwise,
  Bell,
  Broadcast,
  ArrowRight,
  MapTrifold,
  LinkSimple,
  Pause,
  Play,
  Plus,
} from '@phosphor-icons/react'
import { Badge } from './ui/badge-clean'
import { Button } from './ui/button-clean'
import { useLanguage } from './language'
import { IconButton } from './ui/icon-button-clean'
import { SegmentedControl } from './ui/segmented-control-clean'
import { aggregate, intervals, type Incident, type Site } from './stream'
import { CityMap } from './Map'
import { Composer, Details, Feed } from './Panels'
import { browserMode, useLive, type Snapshot } from './useLive'
import { PolicyButton } from './Policy'
import { Decision } from './Decision'
import '@fontsource-variable/geist/index.css'
import '@fontsource-variable/heebo/index.css'
import './style.css'

function App() {
  const { he, t } = useLanguage()
  useEffect(() => {
    document.documentElement.lang = he ? 'he' : 'en'
    document.documentElement.dir = he ? 'rtl' : 'ltr'
    document.title = 'Signal · ' + t('Incident desk')
  }, [he, t])
  const live = useLive()
  if (!live.state)
    return (
      <div className="grid h-dvh place-content-center gap-2 text-center" role="status">
        <h1>Signal</h1>
        {t(live.status)}
      </div>
    )
  return <Workspace key={live.state.epoch} {...live} state={live.state} />
}

function Workspace({
  state,
  device,
  status,
  error,
  send,
  clearError,
  prompt,
  setPrompt,
  progress,
  failed,
  enable,
}: ReturnType<typeof useLive> & { state: Snapshot }) {
  const { he, t, title } = useLanguage()
  const { reports: all, reviewed, acked, corrections, speed, running, done, position, delay, processing } = state
  const [current, open] = useState<string>()
  const [mode, view] = useState('groups')

  const [expanded, changeOpen] = useState<string[]>()
  const [pinSelection, selectPin] = useState(0)
  const [editor, setEditor] = useState<{ location: Site; item?: Incident; create?: boolean }>()
  const replay = device === 'Replay'
  function edit(next?: NonNullable<typeof editor>) {
    if (next && replay && running) send({ action: 'running', value: false })
    setEditor(next)
    if (next && replay) setPrompt(true)
  }
  const [scope, filter] = useState('')
  const [pending, submit] = useState('')
  const [inspection, setInspection] = useState({ id: '', recipients: false })
  const inspect = (id: string, recipients = false) => setInspection({ id, recipients })
  const scenarios = [...new Set(all.flatMap((r) => (r.scenario ? [r.scenario] : [])))]
  const reports = useMemo(() => (scope ? all.filter((r) => r.scenario === scope) : all), [all, scope])
  const desk = useMemo(() => aggregate(reports, reviewed, acked, corrections), [reports, reviewed, acked, corrections])
  const journal = { corrections, send, failure: status || error }
  const latest = reports.at(-1)
  const liveItem = latest && desk.groups.get(desk.storyOf.get(latest.id)!)
  const selected = current ? desk.groups.get(desk.storyOf.get(current)!) : undefined
  const reading = mode === 'groups' && expanded?.[0] ? desk.groups.get(expanded[0]) : undefined
  const active = selected ?? reading ?? liveItem
  const defaultLocation = active?.root ?? state.sites[0]
  const connection = desk.links.find(({ report, prior }) =>
    [report, prior].some((r) => desk.storyOf.get(r.id) === active?.root.id),
  )
  const inbox = mode === 'alerts'
  const ack = (id: string) => send({ action: 'ack', id })
  function switchView(tab: string) {
    open(undefined)
    view(tab)
  }
  const inspected = reports.find((r) => r.id === inspection.id)
  useEffect(() => {
    if (!pending) return
    const report = all.find((r) => r.id === pending)
    if (!report) {
      if (error || status) submit('')
      return
    }
    submit('')
    edit(undefined)
    switchView('groups')
    changeOpen(undefined)
    filter(report.scenario ?? '')
    if (report.scores) inspect(report.id)
  }, [pending, all, error, status])
  function select(id: string) {
    open(id)
  }
  function restart() {
    if (
      confirm(
        t(
          browserMode
            ? 'Clear this simulation and start again?'
            : 'Restart for everyone and clear all manual reports and reviews?',
        ),
      )
    )
      send({ action: 'restart' })
  }
  const locations = new Map<string, Site>(state.sites.map((s) => [s.site, s]))
  for (const r of all) locations.set(r.site, r)
  const disabled = !!status || processing
  const speedOptions = { auto: delay / 1000, ...intervals }
  const playLabel = done
    ? 'Start again'
    : running
      ? 'Pause stream'
      : position === 0
        ? 'Start stream'
        : 'Resume stream'
  const playIcon = done ? (
    <ArrowCounterClockwise />
  ) : running ? (
    <Pause weight="fill" />
  ) : (
    <Play className="rtl:rotate-180" weight="fill" />
  )
  return (
    <div dir={he ? 'rtl' : 'ltr'} className="desk">
      <header>
        <div className="brand">
          <Broadcast size={29} weight="bold" color="#e05430" />
          <h1>Signal</h1>
          {replay ? (
            <button onClick={() => setPrompt(true)} title={t('On-device decisions')}>
              <Badge tone="info">
                {progress !== undefined ? (
                  Math.floor(progress * 100) + '%'
                ) : (
                  <>
                    {t('Replay')}
                    <span className="hidden sm:inline"> · {t('Enable model')}</span>
                  </>
                )}
              </Badge>
            </button>
          ) : (
            <Badge tone={browserMode ? 'success' : 'neutral'}>
              {t('Simulation')}
              {browserMode && (
                <span className="hidden sm:inline" dir="ltr">
                  {' '}
                  · WebGPU
                </span>
              )}
            </Badge>
          )}
        </div>
        <div className="actions">
          <a className="language" href={he ? '#en' : '#he'} lang={he ? 'en' : 'he'}>
            {he ? 'English' : 'עברית'}
          </a>
          <PolicyButton
            journal={journal}
            reviewed={reviewed}
            defaults={state.defaults}
            current={state.settings}
            reports={all}
            replay={replay}
            apply={(settings) => send({ action: 'policy', settings })}
          />
          <button
            className="alerts flex items-center gap-1.5"
            aria-label={
              he ? 'התראות ממתינות ' + desk.alerts.length : 'Alerts, ' + desk.alerts.length + ' pending'
            }
            aria-pressed={inbox}
            onClick={() => switchView(inbox ? 'groups' : 'alerts')}
          >
            <Bell size={20} weight={desk.alerts.length ? 'fill' : 'regular'} />
            {!!desk.alerts.length && <Badge tone="danger" count={desk.alerts.length} />}
          </button>
          <Button variant="secondary" icon={<Plus />} onClick={() => edit({ location: defaultLocation })}>
            {t('New report')}
          </Button>
        </div>
      </header>
      {(status || (error && !editor && !prompt)) && (
        <div
          className="fixed inset-x-0 bottom-4 z-50 mx-auto w-fit rounded-lg bg-red-800 px-4 py-2 text-white"
          role="alert"
        >
          {t(status || error)}
        </div>
      )}
      <div className="sidebar">
        <div className="navigation">
          <div className="scenario-nav flex items-center justify-between gap-2">
            {scenarios.length ? (
              <select
                className="min-w-0 flex-1 truncate"
                aria-label={t('Scenario')}
                value={scope}
                onChange={(e) => {
                  changeOpen(undefined)
                  filter(e.target.value)
                  switchView('groups')
                }}
              >
                <option value="">{t('All scenarios')}</option>
                {scenarios.map((name) => (
                  <option key={name}>{name}</option>
                ))}
              </select>
            ) : (
              <h2>{t('Event stream')}</h2>
            )}
            <Button
              size="sm"
              variant="ghost"
              icon={<Plus />}
              onClick={() => edit({ location: defaultLocation, create: true })}
            >
              {t('New scenario')}
            </Button>
          </div>
          {!selected && !inbox && (
            <SegmentedControl
              aria-label={t('Stream view')}
              fullWidth
              variant="tray"
              value={mode}
              onChange={switchView}
              options={[
                { value: 'groups', label: t('Incidents'), count: desk.stories.length },
                { value: 'reports', label: t('Reports'), count: reports.length },
              ]}
            />
          )}
        </div>
        {selected ? (
          <Details
            desk={desk}
            item={selected}
            select={select}
            close={() => open(undefined)}
            reviewed={reviewed}
            current={current}
            inspect={inspect}
            ack={ack}
            add={() => edit({ item: selected, location: selected.root })}
            review={(item, merge) => {
              if (send({ action: 'review', id: item.root.id, merge })) changeOpen(undefined)
            }}
          />
        ) : (
          <Feed
            key={scope + ':' + pinSelection}
            mode={mode}
            reports={reports}
            desk={desk}
            current={latest?.id}
            expanded={expanded}
            changeOpen={changeOpen}
            inspect={inspect}
            ack={ack}
            select={select}
            close={() => switchView('groups')}
          />
        )}
        <div className="transport">
          {scope ? (
            <Button
              variant="secondary"
              onClick={() => {
                filter('')
                changeOpen(undefined)
                switchView('groups')
              }}
            >
              {t('Back to stream')}
            </Button>
          ) : (
            <>
              <div className="pace flex items-center justify-between gap-2">
                <span className="flex items-center gap-2" role="status">
                  <i data-running={running} />
                  {t(
                    processing
                      ? 'Processing…'
                      : done
                        ? 'Shift complete'
                        : running
                          ? 'Streaming'
                          : position === 0
                            ? 'Ready'
                            : 'Paused',
                  )}
                </span>
                {!done && (
                  <select
                    aria-label={t('Stream speed')}
                    value={speed}
                    disabled={disabled}
                    onChange={(e) => send({ action: 'speed', value: e.target.value })}
                  >
                    {Object.entries(speedOptions).map(([s, seconds]) => (
                      <option key={s} value={s}>
                        {t(s[0].toUpperCase() + s.slice(1))} ·{' '}
                        {s === 'fast' ? t('Bursts') : seconds + (he ? ' שנ׳' : 's')}
                      </option>
                    ))}
                  </select>
                )}
              </div>
              <div className="playback flex items-center gap-2">
                <Button
                  className="grow"
                  disabled={!!status || (processing && !running)}
                  icon={he ? undefined : playIcon}
                  iconRight={he ? playIcon : undefined}
                  onClick={() => {
                    if (done) return restart()
                    if (!running) switchView('groups')
                    send({ action: 'running', value: !running })
                  }}
                >
                  {t(playLabel)}
                </Button>
                {!done && (
                  <>
                    {!running && (
                      <Button
                        variant="secondary"
                        disabled={disabled}
                        iconRight={<ArrowRight className="rtl:rotate-180" weight="bold" />}
                        onClick={() => {
                          switchView('groups')
                          send({ action: 'step', position })
                        }}
                      >
                        {t('Next')}
                      </Button>
                    )}
                    <IconButton
                      label={t('Restart shift')}
                      disabled={
                        disabled ||
                        (!all.length && !running && state.settings.version === 1 && speed === 'auto')
                      }
                      icon={<ArrowCounterClockwise />}
                      onClick={restart}
                    />
                  </>
                )}
              </div>
            </>
          )}
        </div>
      </div>
      <main className="relative isolate min-h-0 overflow-hidden">
        <CityMap
          incidents={desk.incidents}
          connection={connection}
          selected={active}
          latest={latest}
          select={(id) => {
            switchView('groups')
            selectPin((v) => v + 1)
            changeOpen([desk.storyOf.get(id)!])
          }}
          focus={!!selected || !!reading}
          place={(location) => edit({ location })}
        />
        <div className="surface map-key flex items-center gap-2.5 px-3 py-2.5">
          <MapTrifold size={17} weight="duotone" />
          <b>{t('Tel Aviv–Yafo')}</b>
          <Badge tone="warning">{t('Civil defense drill')}</Badge>
          {desk.stories.length > 1 && (
            <span className="hidden sm:inline border-s border-zinc-200 ps-2.5 text-zinc-600">
              {desk.stories.length} {he ? 'אירועים' : 'incidents'}
            </span>
          )}
        </div>
        {!!desk.links.length && (
          <section aria-label={t('Linked reports')} className="surface links-log">
            <h3>
              <LinkSimple size={16} weight="bold" /> {t('Linked reports')} · {desk.links.length}
            </h3>
            <div className="links-items" key={desk.links[0].report.id}>
              {desk.links.map(({ report, prior }) => (
                <button
                  key={report.id}
                  data-active={connection?.report.id === report.id}
                  onClick={() => inspect(report.id)}
                >
                  <span>
                    <bdi>{t(prior.site)}</bdi> ↔ <bdi>{t(report.site)}</bdi>
                  </span>
                  <b>
                    <bdi>{title(report)}</bdi>
                  </b>
                </button>
              ))}
            </div>
          </section>
        )}
      </main>
      {inspected && (
        <Decision
          key={inspected.id}
          showRecipients={inspection.recipients}
          saveRecipients={(id, recipients) => send({ action: 'recipients', id, recipients })}
          editor={{ ...journal, desk }}
          report={inspected}
          reports={reports}
          device={device}
          reviewed={reviewed[inspected.id]}
          close={() => inspect('')}
        />
      )}
      {prompt && replay && (
        <ModelPrompt
          progress={progress}
          failed={failed}
          enable={enable}
          close={() => {
            clearError()
            setPrompt(false)
            setEditor(undefined)
          }}
        />
      )}
      {editor && !replay && (
        <Composer
          {...editor}
          scenarios={scenarios}
          scope={scope || selected?.root.scenario || ''}
          busy={!!pending}
          failure={status || error}
          close={() => {
            edit(undefined)
            clearError()
          }}
          sites={[...new Map(locations).set(editor.location.site, editor.location).values()]}
          save={(r) => {
            if (send({ action: 'report', report: r, create: editor.create })) submit(r.id)
          }}
        />
      )}
    </div>
  )
}

function ModelPrompt({
  progress,
  failed,
  enable,
  close,
}: {
  progress?: number
  failed: boolean
  enable: () => void
  close: () => void
}) {
  const { t } = useLanguage()
  const loading = progress !== undefined
  return (
    <dialog
      ref={(node) => {
        if (node && !node.open) node.showModal()
      }}
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
      aria-label={t('On-device decisions')}
    >
      <div className="grid gap-4 p-6">
        <div className="flex items-center gap-2 text-sm">
          <Broadcast size={22} color="#e05430" weight="bold" />
          Signal · Typical
        </div>
        <h2>{t('On-device decisions')}</h2>
        <p className="text-sm text-zinc-600">
          {t(
            'Replay uses recorded scores. Enable the model to write reports and create scenarios. Your reports stay in this browser.',
          )}
        </p>
        {(failed || !navigator.gpu) && (
          <p role="alert">
            {t('Could not load the model. Try desktop Chrome with WebGPU, or continue the replay.')}
          </p>
        )}
        {navigator.gpu &&
          (loading ? (
            <div aria-live="polite">
              <div className="flex justify-between text-sm">
                <span>{t('Loading History model…')}</span>
                <bdi>{Math.floor(progress * 100)}%</bdi>
              </div>
              <progress className="w-full accent-orange-600" max={1} value={progress} />
            </div>
          ) : (
            <Button onClick={enable}>{t('Enable model · 1.42 GB')}</Button>
          ))}
        <Button variant="secondary" onClick={close}>
          {t(loading ? 'Continue while loading' : 'Back to replay')}
        </Button>
        <small>
          {t('Synthetic demo. Use fictional reports only.')}{' '}
          <a href="/model/QWEN-LICENSE.txt" target="_blank" rel="noreferrer" className="underline">
            Qwen3 · Apache 2.0
          </a>
        </small>
      </div>
    </dialog>
  )
}

createRoot(document.getElementById('root')!).render(
  <MotionConfig reducedMotion="user">
    <App />
  </MotionConfig>,
)
