'use client'
import { useRef, useState, useEffect } from 'react'
import { motion } from 'motion/react'
import {
  ArrowRight,
  Buildings,
  CaretDown,
  CaretRight,
  Clock,
  FunnelSimple,
  GitMerge,
  MapPin,
  MagnifyingGlass,
  PaperPlaneTilt,
  Radio,
  WarningCircle,
  X,
} from '@phosphor-icons/react'
import { Badge } from './ui/badge-clean'
import { Button } from './ui/button-clean'
import { useLanguage } from './language'
import { IconButton } from './ui/icon-button-clean'
import { SymbolIcon, kinds } from './Map'
import { sourceName, time, type Report, type Incident, type Site, type Story, type aggregate } from './stream'

import { Percent } from './Decision'

type Desk = ReturnType<typeof aggregate>
type Select = (id: string) => void
type Inspect = (id: string, recipients?: boolean) => void

function Source({ source }: { source: string }) {
  const { t } = useLanguage()
  const Icon = source === 'telegram' ? PaperPlaneTilt : source === 'operational' ? Radio : Buildings
  return (
    <span className="inline-flex items-center gap-1.5">
      <Icon size={14} weight="fill" className={'source-' + source} />
      {t(sourceName[source])}
    </span>
  )
}

function StoryCard({
  story,
  desk,
  expanded,
  toggle,
  select,
  inspect,
  ack,
}: {
  story: Story
  desk: Desk
  expanded: boolean
  toggle: () => void
  select: Select
  inspect: Inspect
  ack: Select
}) {
  const { he, t, title, count } = useLanguage()
  const { root, reports } = story
  const [showAll, setShowAll] = useState(false)
  const shown = showAll ? reports : reports.slice(-3)
  const last = reports.at(-1)!
  const alert = desk.alerts.find((a) => desk.storyOf.get(a.report.id) === root.id)
  const pending = desk.groups.get(root.id)?.candidate
  const link = desk.links.find(({ report, prior }) =>
    [report, prior].some((r) => desk.storyOf.get(r.id) === root.id),
  )
  const route = last.routing
  const names = route?.centers
    .filter((c) => (last.recipients ? last.recipients.includes(c.id) : c.proposed))
    .map((c) => (he ? c.he : c.name))
  return (
    <motion.article
      layout="position"
      transition={{ duration: 0.22, ease: [0.2, 0.75, 0.25, 1] }}
      className="story"
      data-story={root.id}
      data-open={expanded}
    >
      <button type="button" className="story-head" aria-expanded={expanded} onClick={toggle}>
        <span className="category" data-kind={root.kind}>
          <SymbolIcon kind={root.kind} size={20} />
        </span>
        <span className="min-w-0 flex-1">
          <span className="flex items-baseline gap-2">
            <strong className="flex-1">
              <bdi>{title(root)}</bdi>
            </strong>
            <time>{time(last.minute)}</time>
          </span>
          <span className="story-meta">
            <bdi>{t(root.site)}</bdi>
            <span>·</span>
            {count(reports.length, 'report')}
            {root.scenario && <bdi>{root.scenario}</bdi>}
          </span>
          {!expanded && last !== root && (
            <span className="block truncate text-sm text-zinc-700">
              <bdi>{title(last)}</bdi>
            </span>
          )}
          {!expanded && (alert || story.closed) && (
            <Badge tone={story.closed ? 'success' : 'warning'}>
              {t(story.closed ? 'Closed' : alert!.reason)}
            </Badge>
          )}
        </span>
        <CaretDown className="shrink-0 text-zinc-500" size={15} weight="bold" />
      </button>
      {expanded && (
        <div className="story-content">
          {link && (
            <button className="cross-link" onClick={() => inspect(link.report.id)}>
              <GitMerge weight="bold" size={16} />
              <span>
                {t('Report link')} · {t(link.report.site === root.site ? link.prior.site : link.report.site)}
              </span>
              <CaretRight className="ms-auto rtl:rotate-180" size={13} />
            </button>
          )}
          <div className="story-events">
            {[...shown].reverse().map((r, i) => {
              const owner = desk.groups.get(desk.owners.get(r.id)!)!
              const related = owner.root.id !== root.id
              const correction = desk.corrected.get(r.id)
              const change = correction?.kind === 'duplicate' ? 'Duplicate'
                : correction ? 'Operator decision'
                : r === owner.root
                  ? pending
                    ? 'Needs review'
                    : related
                      ? 'Related incident'
                      : 'New incident'
                  : r.attach
                    ? 'Grouped'
                    : (r.scores?.[1]?.label ?? 'Grouped')
              if (i > 0)
                return (
                  <button key={r.id} className="story-event older-event" onClick={() => inspect(r.id)}>
                    <span className="story-source">
                      <time>{time(r.minute)}</time>
                      <Source source={r.source} />
                      <span>{t(change)}</span>
                    </span>
                    <span className="flex items-center justify-between gap-2">
                      <bdi>{title(r)}</bdi>
                      <CaretRight className="rtl:rotate-180 shrink-0" size={13} />
                    </span>
                  </button>
                )
              return (
                <article className="story-event" data-newest="true" key={r.id}>
                  <div className="story-source">
                    <time>{time(r.minute)}</time>
                    <Source source={r.source} />
                    <span className="change" data-warning={!!owner.candidate || change === 'Conflict'}>
                      {t(change)}
                    </span>
                  </div>
                  {!correction && r.advice && (r.advice.examples.length > 0 || r.advice.policy !== r.advice.baseline) && (
                    <button className="mb-1 text-xs font-medium text-teal-800 underline" onClick={() => inspect(r.id)}>
                      {t(r.advice.examples.length ? 'With feedback' : 'Policy model')} · {t('View decision')}
                    </button>
                  )}
                  {r !== root && (
                    <h3>
                      <bdi>{title(r)}</bdi>
                    </h3>
                  )}
                  {related && r !== owner.root && (
                    <small>
                      {t('Related incident')} · <bdi>{title(owner.root)}</bdi>
                    </small>
                  )}
                  <p dir="auto" className="report-text">
                    {r.text}
                  </p>
                  <button className="decision-link" onClick={() => inspect(r.id)}>
                    {t('Decision details')}
                    <CaretRight className="rtl:rotate-180" size={13} />
                  </button>
                </article>
              )
            })}
          </div>
          {reports.length > 3 && (
            <button className="older-toggle" aria-expanded={showAll} onClick={() => setShowAll(!showAll)}>
              {showAll ? t('Show fewer reports') : t('Earlier reports') + ' (' + (reports.length - 3) + ')'}
              <CaretDown size={12} />
            </button>
          )}
          {names && (
            <button className="route-summary" onClick={() => inspect(last.id, true)}>
              <PaperPlaneTilt size={18} />
              <span className="min-w-0 flex-1">
                <b>
                  {t(
                    last.recipients
                      ? 'Selected recipients'
                      : route?.review
                        ? 'Review recipients'
                        : 'Suggested recipients',
                  )}
                </b>
                <span className="mt-0.5 block">{names.join(' · ') || t('No recipients')}</span>
              </span>
              <CaretRight className="rtl:rotate-180" size={14} />
            </button>
          )}
          <div className="story-actions">
            {alert ? (
              <>
                <span className="flex items-center gap-1 text-amber-800">
                  <WarningCircle weight="fill" size={15} />
                  {t(alert.reason)}
                </span>
                <button onClick={() => (pending ? select(alert.report.id) : ack(alert.report.id))}>
                  {t(pending ? 'Review' : 'Acknowledge')}
                </button>
              </>
            ) : (
              <span className="text-zinc-500">{t(story.closed ? 'Closed' : 'Open')}</span>
            )}
            <button className="ms-auto inline-flex items-center gap-1" onClick={() => select(root.id)}>
              <Clock size={15} />
              {t('Timeline')}
            </button>
          </div>
        </div>
      )}
    </motion.article>
  )
}

export function Feed({
  reports,
  desk,
  current,
  select,
  inspect,
  ack,
  expanded,
  changeOpen,
  mode,
  close,
}: {
  reports: Report[]
  desk: Desk
  current?: string
  select: Select
  inspect: Inspect
  ack: Select
  expanded?: string[]
  changeOpen: (ids?: string[]) => void
  mode: string
  close: () => void
}) {
  const { t, title } = useLanguage()
  const alertsOnly = mode === 'alerts'
  const [query, search] = useState('')
  const [source, filter] = useState('')
  const [filters, expand] = useState(false)
  const { stories, owners, alerts } = desk
  const list = useRef<HTMLDivElement>(null)
  const open = expanded ?? (stories.length ? [stories[0].root.id] : [])
  const focus = expanded?.[0]
  useEffect(() => {
    if (!list.current) return
    if (!expanded) list.current.scrollTop = 0
    else if (focus)
      list.current
        .querySelector<HTMLElement>('[data-story="' + focus + '"] .story-head')
        ?.scrollIntoView({ block: 'start' })
  }, [focus, mode, expanded === undefined])
  if (!reports.length && !alertsOnly)
    return (
      <aside className="feed grid min-h-0 place-content-center gap-2 overflow-y-auto px-6 text-center">
        <Radio className="mx-auto text-zinc-400" size={30} />
        <h3>{t('No reports yet')}</h3>
        <p className="max-w-64 text-sm text-zinc-500">
          {t('Start the stream or select Next to see the first report.')}
        </p>
      </aside>
    )
  const grouped = mode === 'groups'
  const matches = (r: Report) =>
    (!source || r.source === source) &&
    [r.site, r.title, t(r.site), r.titleHe, r.text]
      .join(' ')
      .toLowerCase()
      .includes(query.trim().toLowerCase())
  const visible = grouped ? stories.filter((s) => s.reports.some(matches)) : []
  const rows = alertsOnly ? alerts.map((a) => a.report) : reports.filter(matches).reverse()
  return (
    <aside className="feed flex min-h-0 flex-col bg-white">
      <div className="grid gap-2 px-4 py-2.5">
        {alertsOnly ? (
          <div className="flex items-center justify-between">
            <h2>
              {t('Alert inbox')} · {rows.length}
            </h2>
            <IconButton icon={<X />} label={t('Back to stream')} onClick={close} />
          </div>
        ) : (
          <>
            <div className="flex items-center gap-2">
              <div className="search flex min-w-0 grow items-center gap-2">
                <MagnifyingGlass size={17} />
                <input
                  type="search"
                  placeholder={t('Search reports or places')}
                  aria-label={t('Search reports or places')}
                  value={query}
                  onChange={(e) => search(e.target.value)}
                />
              </div>
              <IconButton
                icon={<FunnelSimple />}
                label={t('Filter sources')}
                pressed={filters || !!source}
                onClick={() => expand(!filters)}
              />
            </div>
            {grouped && expanded && (
              <button className="follow" onClick={() => changeOpen()}>
                {t('Follow latest updates')}
              </button>
            )}
            {(filters || source) && (
              <label className="flex items-center justify-between text-sm">
                {t('Source')}
                <select value={source} onChange={(e) => filter(e.target.value)}>
                  <option value="">{t('All sources')}</option>
                  {Object.entries(sourceName).map(([k, name]) => (
                    <option key={k} value={k}>
                      {t(name)}
                    </option>
                  ))}
                </select>
              </label>
            )}
          </>
        )}
      </div>
      <div
        ref={list}
        data-stories={grouped}
        key={alertsOnly ? 'alerts' : mode}
        className="min-h-0 flex-1 overflow-y-auto border-t border-zinc-200"
      >
        {!(grouped ? visible : rows).length && (
          <div className="p-7 text-center text-sm text-zinc-500">
            {t(alertsOnly ? 'All alerts reviewed' : 'No results. Try a different source or search.')}
          </div>
        )}
        {grouped
          ? visible.map((story) => {
              const id = story.root.id
              const shown = open.includes(id)
              return (
                <StoryCard
                  key={id}
                  story={story}
                  desk={desk}
                  expanded={shown}
                  toggle={() => changeOpen(shown ? open.filter((key) => key !== id) : [id, ...open])}
                  select={select}
                  inspect={inspect}
                  ack={ack}
                />
              )
            })
          : rows.map((r) => {
              const id = owners.get(r.id)!
              const alert = alerts.find((a) => a.report.id === r.id)
              return (
                <motion.button
                  key={r.id}
                  type="button"
                  initial={r === reports.at(-1) ? { opacity: 0, y: -6 } : false}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.18 }}
                  layout="position"
                  data-current={current === r.id}
                  className="feed-item flex w-full items-start gap-3 text-start"
                  onClick={() => select(r.id)}
                >
                  <span className="category" data-kind={r.kind}>
                    <SymbolIcon kind={r.kind} />
                  </span>
                  <span className="grid min-w-0 grow gap-1">
                    <span className="flex items-baseline justify-between gap-2">
                      <strong className="truncate">{title(r)}</strong>
                      <time>{time(r.minute)}</time>
                    </span>
                    <span className="truncate text-[13px] text-zinc-500">
                      {t(r.site)}
                      {r.scenario && (
                        <>
                          {' '}
                          · <bdi>{r.scenario}</bdi>
                        </>
                      )}
                    </span>
                    <span className="mt-1 flex items-center gap-2 text-xs text-zinc-500">
                      <Source source={r.source} />
                      {alert ? (
                        <Badge tone="warning">{t(alert.reason)}</Badge>
                      ) : (
                        id !== r.id && (
                          <span className="inline-flex items-center gap-1 text-emerald-700">
                            <GitMerge size={13} />
                            {t('Grouped')}
                          </span>
                        )
                      )}
                    </span>
                  </span>
                </motion.button>
              )
            })}
      </div>
    </aside>
  )
}

function Entry({
  report: r,
  first,
  linked,
  manual,
  inspect,
  selected,
}: {
  selected: boolean
  report: Report
  first: boolean
  linked: boolean
  manual: boolean
  inspect: Inspect
}) {
  const { t, title } = useLanguage()
  return (
    <article data-selected={selected} className="entry relative grid gap-1.5">
      <span className="flex items-center justify-between gap-2 text-xs text-zinc-500">
        <Source source={r.source} />
        <time>{time(r.minute)}</time>
      </span>
      {!first && <strong>{title(r)}</strong>}
      <p dir="auto" className="report-text">
        {r.text}
      </p>
      <button className="decision-link" onClick={() => inspect(r.id)}>
        <GitMerge size={15} />
        <span>{t('View decision')}</span>
        <ArrowRight size={13} className="rtl:rotate-180" />
      </button>
      <span className="text-xs text-zinc-500">
        {linked ? (
          t('Related incident')
        ) : manual || r.attach || r.separate ? (
          t('Operator decision')
        ) : !r.scores ? (
          t('No prior incident')
        ) : (
          <>
            {t(r.scores[1].label)} · <Percent p={r.scores[1].p} />
          </>
        )}
      </span>
    </article>
  )
}

export function Details({
  item,
  desk,
  close,
  select,
  ack,
  review,
  reviewed,
  current,
  inspect,
  add,
}: {
  item: Incident
  desk: Desk
  close: () => void
  select: Select
  ack: (id: string) => void
  review: (item: Incident, merge: boolean) => void
  reviewed: Record<string, boolean>
  current?: string
  inspect: Inspect
  add: () => void
}) {
  const { t, title, count } = useLanguage()
  const r = item.root
  const timeline = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (current && current !== r.id)
      timeline.current?.querySelector('[data-selected=true]')?.scrollIntoView({ block: 'start' })
  }, [current, r.id])
  const story = desk.stories.find((s) => s.root.id === r.id)!
  const sources = new Set(story.reports.map((t) => t.source)).size
  const nearby = desk.stories.filter(
    (g) => g !== story && g.root.site === r.site && g.root.scenario === r.scenario,
  )
  const alerts = desk.alerts.filter((a) => desk.storyOf.get(a.report.id) === r.id)
  const last = alerts[0]
  const candidate = item.candidate && desk.groups.get(item.candidate)
  return (
    <section className="details flex min-h-0 flex-col bg-white" aria-label={t('Incident details')}>
      <div className="flex items-center justify-between border-b border-zinc-200 px-5 py-3">
        <span className="flex items-center gap-2 text-[13px] font-medium text-zinc-500">
          {t('Incident details')}
          <span className="text-zinc-300">/</span> <bdi dir="ltr">#{r.id}</bdi>
        </span>
        <IconButton label={t('Close incident')} icon={<X />} onClick={close} />
      </div>
      <div className="min-h-0 overflow-y-auto px-5 py-4" key={r.id}>
        <div className="flex items-center gap-2">
          <span className="category" data-kind={r.kind}>
            <SymbolIcon kind={r.kind} size={22} />
          </span>
          <Badge dot tone={story.closed ? 'success' : candidate ? 'warning' : 'info'}>
            {t(story.closed ? 'Closed' : candidate ? 'Needs review' : 'Open')}
          </Badge>
        </div>
        {r.scenario && (
          <p className="mt-3 break-words text-xs text-zinc-500">
            {t('Scenario')} · <bdi>{r.scenario}</bdi>
          </p>
        )}
        <h2 className="mt-3 text-[22px] leading-tight">{title(r)}</h2>
        <div className="mt-2 flex items-center gap-1.5 text-[13px] text-zinc-500">
          <MapPin size={15} />
          {t(r.site)}
        </div>
        <div className="mt-3 flex items-center gap-2 text-xs text-zinc-500">
          <Clock size={14} />
          {time(r.minute)}
          <span>·</span>
          {count(story.reports.length, 'report')}
          <span>·</span>
          {count(sources, 'source')}
        </div>
        {candidate ? (
          <div className="notice">
            <b>{t(last?.reason ?? 'Uncertain match')}</b>
            <p>
              {t('Group with')} <bdi>{title(candidate.root)}</bdi>?
            </p>
            <div className="mt-2 flex gap-2">
              <Button size="sm" onClick={() => review(item, true)}>
                {t('Group')}
              </Button>
              <Button variant="secondary" size="sm" onClick={() => review(item, false)}>
                {t('Keep separate')}
              </Button>
            </div>
          </div>
        ) : (
          last && (
            <div className="notice flex items-center justify-between gap-2">
              <b className="flex items-center gap-1.5">
                <WarningCircle size={17} weight="fill" />
                {t(last.reason)}
                {alerts.length > 1 && ' · ' + alerts.length}
              </b>
              <Button variant="secondary" size="sm" onClick={() => ack(last.report.id)}>
                {t('Acknowledge')}
              </Button>
            </div>
          )
        )}
        <div className="my-5 flex items-center justify-between border-t border-zinc-200 pt-4">
          <h3>{t('Timeline')}</h3>
          <span className="text-xs text-zinc-500">{t('Latest first')}</span>
        </div>
        <div ref={timeline} className="timeline">
          {[...story.reports].reverse().map((t) => (
            <Entry
              selected={current === t.id}
              inspect={inspect}
              key={t.id}
              report={t}
              first={t === r}
              linked={t !== r && desk.owners.get(t.id) === t.id}
              manual={t.id in reviewed || desk.corrected.has(t.id)}
            />
          ))}
        </div>
        {!!nearby.length && (
          <div className="grid gap-2 border-t border-zinc-200 pt-4">
            <h3>{t('At this location')}</h3>
            {nearby.map((g) => (
              <button
                className="related flex items-center gap-2 text-start"
                key={g.root.id}
                onClick={() => select(g.root.id)}
              >
                <span className="min-w-0 flex-1 truncate">{title(g.root)}</span>
                <ArrowRight className="rtl:rotate-180" />
              </button>
            ))}
          </div>
        )}
      </div>
      <div className="grid border-t border-zinc-200 p-4">
        <Button variant="secondary" onClick={add}>
          {t('Add update')}
        </Button>
      </div>
    </section>
  )
}

export function Composer({
  location,
  item,
  sites,
  create,
  scenarios,
  scope,
  busy,
  failure,
  save,
  close,
}: {
  location: Site
  item?: Incident
  sites: Site[]
  create?: boolean
  scope: string
  scenarios: string[]
  busy: boolean
  failure: string
  save: (report: Report) => void
  close: () => void
}) {
  const { t, title } = useLanguage()
  const dialog = useRef<HTMLDialogElement>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    dialog.current!.showModal()
  }, [])
  return (
    <dialog
      ref={dialog}
      onCancel={(e) => (busy ? e.preventDefault() : close())}
      aria-label={t('Report editor')}
    >
      <form
        className="grid gap-4 p-6"
        onSubmit={(e) => {
          e.preventDefault()
          if (busy) return
          setError('')
          const data = new FormData(e.currentTarget)
          const read = (name: string) => String(data.get(name) ?? '').trim()
          if (!read('title') || !read('text')) return setError(t('Enter a title and a report.'))
          if (create && !read('scenario')) return setError(t('Enter a scenario name.'))
          const point = sites.find((s) => s.site === read('site')) ?? location
          save({
            manual: true,
            id: crypto.randomUUID().slice(0, 8),
            scenario: item ? item.root.scenario : read('scenario') || undefined,
            separate: read('policy') === 'separate',
            source: read('source'),
            kind: item?.root.kind ?? read('kind'),
            title: read('title'),
            text: read('text'),
            lat: point.lat,
            lng: point.lng,
            site: point.site,
            minute: 0,
            attach: read('policy') === 'attach' ? item?.root.id : undefined,
            urgent: data.has('urgent'),
          })
        }}
      >
        <div className="flex items-center justify-between">
          <h2>{t(create ? 'New scenario' : item ? 'Add update' : 'New report')}</h2>
          <IconButton label={t('Cancel')} disabled={busy} icon={<X />} onClick={close} />
        </div>
        {create ? (
          <label>
            {t('Scenario name')}
            <input name="scenario" autoFocus required maxLength={50} dir="auto" />
            <small>
              {t('Start with one incident. Add reports to test how they group within this scenario.')}
            </small>
          </label>
        ) : (
          !item &&
          !!scenarios.length && (
            <label>
              {t('Scenario')}
              <select name="scenario" defaultValue={scope}>
                <option value="">{t('Simulated shift')}</option>
                {scenarios.map((name) => (
                  <option key={name}>{name}</option>
                ))}
              </select>
            </label>
          )
        )}
        {item ? (
          <span>
            {item.root.scenario && (
              <>
                <bdi>{item.root.scenario}</bdi> ·{' '}
              </>
            )}
            <bdi>{title(item.root)}</bdi> · <bdi>{t(location.site)}</bdi>
          </span>
        ) : (
          <label>
            {t('Location')}
            <select name="site" defaultValue={location.site}>
              {sites.map((s) => (
                <option key={s.site} value={s.site}>
                  {t(s.site)}
                </option>
              ))}
            </select>
            {!create && <small>{t('Click anywhere on the map to choose a new location.')}</small>}
          </label>
        )}
        <div className="flex gap-3">
          <label>
            {t('Source')}
            <select name="source">
              {Object.entries(sourceName).map(([k, v]) => (
                <option key={k} value={k}>
                  {t(v)}
                </option>
              ))}
            </select>
          </label>
          {!item && (
            <label>
              {t('Type')}
              <select name="kind" defaultValue="other">
                {Object.keys(kinds).map((k) => (
                  <option key={k} value={k}>
                    {t(k)}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>
        <label>
          {t('Title')}
          <input autoFocus={!create} name="title" dir="auto" maxLength={80} required />
        </label>
        <label>
          {t('Report')}
          <textarea name="text" dir="auto" maxLength={800} rows={3} required />
        </label>
        {!create && (
          <label>
            {t('Grouping policy')}
            <select name="policy">
              <option value="auto">{t('Let the model decide')}</option>
              {item && <option value="attach">{t('Attach to this incident')}</option>}
              <option value="separate">{t('Start a separate incident')}</option>
            </select>
          </label>
        )}
        <label className="flex-row items-center">
          <input type="checkbox" name="urgent" />
          {t('Raise an alert')}
        </label>
        {(error || failure) && (
          <div role="alert" className="text-red-700">
            {error || t(failure)}
          </div>
        )}
        <small>
          {t(
            import.meta.env.MODE === 'browser'
              ? 'Synthetic demo. Use fictional reports only.'
              : 'Shared demo. Use fictional reports only.',
          )}
        </small>
        <Button loading={busy} type="submit">
          {t(busy ? 'Processing…' : create ? 'Create scenario' : 'Submit report')}
        </Button>
      </form>
    </dialog>
  )
}
