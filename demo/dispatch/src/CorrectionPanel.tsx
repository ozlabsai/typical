import { useState } from 'react'
import { ArrowCounterClockwise, PencilSimple } from '@phosphor-icons/react'
import { actions, needsTarget, type Action, type Correction, type Scope } from './corrections'
import { useLanguage } from './language'
import { type aggregate, type Report } from './stream'
import { Button } from './ui/button-clean'

export type Journal = {
  corrections: Correction[]
  send: (cmd: object) => boolean
  failure: string
}
export type EditorProps = Journal & { desk: ReturnType<typeof aggregate> }
const labels = {
  move: 'Move report',
  split: 'Start a separate incident',
  link: 'Separate but related',
  duplicate: 'Mark as duplicate',
  merge: 'Merge entire incident',
  close: 'Mark resolved',
  reopen: 'Reopen incident',
}
const outcomes = {
  join: 'Grouped',
  split: 'New incident',
  link: 'Separate but related',
  review: 'Needs review',
}

export function History({ reports, journal }: { reports: Report[]; journal: Journal }) {
  const { t, title } = useLanguage()
  const { corrections, send, failure } = journal
  if (!corrections.length) return null
  const name = (id: string) => title(reports.find((r) => r.id === id)!)
  return (
    <details className="rounded-xl border border-zinc-200 px-3 py-2 text-sm">
      <summary className="font-medium">
        {t('Correction history')} · {corrections.length}
      </summary>
      <ol className="divide-y divide-zinc-100">
        {corrections
          .slice()
          .reverse()
          .map((edit, i) => (
            <li key={corrections.length - i} className="grid gap-1 py-2">
              <bdi>{name(edit.id)}</bdi>
              <span>
                {t(labels[edit.kind])}
                {edit.target && (
                  <>
                    {' '}
                    · <bdi>{name(edit.target)}</bdi>
                  </>
                )}
              </span>
              {edit.reason && <small dir="auto">{edit.reason}</small>}
              {edit.delta && (
                <small>
                  {t(edit.scope === 'incident' ? 'Learn for this incident' : 'Learn for this scenario')}
                </small>
              )}
              {i === 0 && (
                <Button
                  size="sm"
                  icon={<ArrowCounterClockwise />}
                  variant="secondary"
                  onClick={() => send({ action: 'undo', revision: corrections.length })}
                >
                  {t('Undo last correction')}
                </Button>
              )}
            </li>
          ))}
      </ol>
      {failure && <p role="alert">{t(failure)}</p>}
    </details>
  )
}

export function CorrectionPanel({
  report: r,
  editor,
  reports,
}: {
  report: Report
  editor: EditorProps
  reports: Report[]
}) {
  const { t, title, count } = useLanguage()
  const { desk, corrections, send, failure } = editor
  const current = desk.groups.get(desk.owners.get(r.id)!)!
  const [editing, setEditing] = useState(false)
  const [kind, setKind] = useState<Action>()
  const [target, setTarget] = useState('')
  const [query, setQuery] = useState('')
  const [reason, setReason] = useState('')
  const [scope, setScope] = useState<Scope>('once')
  const alternatives = desk.incidents.filter(
    (g) => g !== current && !g.candidate && g.root.scenario === r.scenario,
  )
  const canSplit = current.reports.length > 1 || !!current.related || !!current.candidate
  const available = actions.filter((k) =>
    needsTarget(k)
      ? alternatives.length > 0 && (k !== 'merge' || current.reports.length > 1)
      : k === 'split'
        ? canSplit
        : k === 'reopen'
          ? current.closed
          : !current.closed,
  )
  const action = kind && available.includes(kind) ? kind : canSplit ? 'split' : available[0]
  const candidates = alternatives.filter((g) =>
    [title(g.root), t(g.root.site), ...g.reports.map((p) => p.text)]
      .join(' ')
      .toLowerCase()
      .includes(query.trim().toLowerCase()),
  )
  const destination = candidates.find((g) => g.root.id === target)
  const teachable = !['close', 'reopen', 'merge'].includes(action)
  const last = corrections.at(-1)
  const edit = desk.corrected.get(r.id)
  const advice = r.advice
  const name = (id: string) => title(reports.find((p) => p.id === id)!)
  const score = (p?: number) => (p == null ? null : <bdi dir="ltr">{(p * 100).toFixed(1)}%</bdi>)
  return (
    <section className="correction grid gap-2 rounded-xl border border-zinc-200 p-3 text-sm">
      <div className="flex items-center justify-between gap-2">
        <span className="grid min-w-0">
          <small>
            {t('Current incident')} · {t(current.closed ? 'Closed' : 'Open')}
          </small>
          <bdi className="font-semibold">{title(current.root)}</bdi>
        </span>
        <Button variant="secondary" size="sm" icon={<PencilSimple />} onClick={() => setEditing(!editing)}>
          {t(editing ? 'Cancel' : 'Correct decision')}
        </Button>
      </div>
      {edit && (
        <div className="text-teal-800">
          {t(labels[edit.kind])}
          {edit.reason && (
            <>
              {' '}
              · <bdi>{edit.reason}</bdi>
            </>
          )}
          {edit.delta && (
            <p>{t(edit.scope === 'incident' ? 'Learn for this incident' : 'Learn for this scenario')}</p>
          )}
        </div>
      )}
      {!editing && last && (last.id === r.id || last === edit) && (
        <button
          className="justify-self-start text-xs font-medium underline"
          onClick={() => send({ action: 'undo', revision: corrections.length })}
        >
          {t('Undo last correction')}
        </button>
      )}
      {editing && (
        <form
          className="grid gap-3 border-t border-zinc-100 pt-3"
          onSubmit={(e) => {
            e.preventDefault()
            if (
              send({
                action: 'correct',
                revision: corrections.length,
                id: r.id,
                kind: action,
                target: needsTarget(action) ? destination?.root.id : undefined,
                reason,
                scope: teachable ? scope : 'once',
              })
            ) {
              setEditing(false)
              setReason('')
              setScope('once')
              setTarget('')
              setQuery('')
              setKind(undefined)
            }
          }}
        >
          <label>
            {t('Correction')}
            <select
              value={action}
              onChange={(e) => {
                setKind(e.target.value as Action)
                setTarget('')
                setQuery('')
              }}
            >
              {available.map((k) => (
                <option key={k} value={k}>
                  {t(labels[k])}
                </option>
              ))}
            </select>
          </label>
          {needsTarget(action) && (
            <>
              {alternatives.length > 3 && (
                <input
                  type="search"
                  aria-label={t('Find an incident')}
                  placeholder={t('Find an incident')}
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
              )}
              <label>
                {t('Destination incident')}
                <select
                  required
                  value={destination?.root.id ?? ''}
                  onChange={(e) => setTarget(e.target.value)}
                >
                  <option value="">{t('Choose an incident')}</option>
                  {candidates.map((g) => (
                    <option value={g.root.id} key={g.root.id}>
                      {title(g.root)} · {t(g.root.site)} · #{g.root.id}
                    </option>
                  ))}
                </select>
              </label>
            </>
          )}
          {action === 'merge' && (
            <b className="text-amber-800">
              {t('Move all reports')} · {count(current.reports.length, 'report')}
            </b>
          )}
          <label>
            {t('Reason (optional)')}
            <input maxLength={240} dir="auto" value={reason} onChange={(e) => setReason(e.target.value)} />
          </label>
          {teachable && (
            <label>
              {t('Learning scope')}
              <select value={scope} onChange={(e) => setScope(e.target.value as Scope)}>
                <option value="once">{t('Only correct this report')}</option>
                <option value="incident">{t('Learn for this incident')}</option>
                <option value="scenario">{t('Learn for this scenario')}</option>
              </select>
              {scope !== 'once' && (
                <small>
                  {t('Similar future reports under this instruction can change until restart or undo.')}
                </small>
              )}
            </label>
          )}
          <Button type="submit" disabled={needsTarget(action) && !destination}>
            {t('Save correction')}
          </Button>
        </form>
      )}
      {failure && (
        <p role="alert" className="text-red-800">
          {t(failure)}
        </p>
      )}
      {advice && (r.settings?.instruction || advice.examples.length > 0) && (
        <div className="grid gap-1 rounded-lg bg-teal-50 p-3 text-xs text-teal-950">
          <b>{t('At arrival')}</b>
          <span>
            {t('Original model')} · {t(r.scores![0].label)} {score(r.scores?.[0].p)}
          </span>
          {r.settings?.instruction && (
            <>
              <bdi>{r.settings.instruction}</bdi>
              <span>
                {t('Policy model')} · {t(outcomes[advice.policy])} {score(advice.policyScore)}
              </span>
            </>
          )}
          {!!advice.examples.length && (
            <>
              <span>
                {t('With feedback')} · {t(outcomes[advice.outcome])} {score(advice.score)}{' '}
                {['link', 'join'].includes(advice.outcome) && <bdi>{name(advice.anchor)}</bdi>}
              </span>
              {advice.examples.map((id) => (
                <span key={id}>
                  {t('Learned from')} · <bdi>{name(id)}</bdi>
                </span>
              ))}
            </>
          )}
          <small>{t('Each model scores a different question. Scores are uncalibrated.')}</small>
        </div>
      )}
    </section>
  )
}
