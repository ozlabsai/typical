import { History, type Journal } from './CorrectionPanel'
import { advise, type Context } from './learning'
import { policies } from './policyFeatures'
import { useEffect, useRef, useState } from 'react'
import { CaretDown, SlidersHorizontal, X } from '@phosphor-icons/react'
import { useLanguage } from './language'
import { aggregate, policy, type Report, type Settings, type Thresholds } from './stream'
import { Button } from './ui/button-clean'
import { IconButton } from './ui/icon-button-clean'

const controls = [
  ['merge', 'Automatic grouping', 'Lower matches go to review.', 'Reviews'],
  [
    'scenario',
    'Shared scenario',
    'Show related incidents on one card. Explicit links stay visible.',
    'Scenario links',
  ],
  ['conflict', 'Conflict alerts', 'Priority reports still raise alerts.', 'Conflict alerts'],
  ['recipient', 'Recipient suggestions', 'Operators always choose the final recipients.', 'Suggestions'],
] as const

function preview(reports: Report[], settings: Settings, ctx: Context) {
  const counts = { grouped: 0, merge: 0, scenario: 0, conflict: 0, recipient: 0 }
  for (const report of reports) {
    const advice = advise(report, settings, ctx)
    const action = policy({ ...report, advice }, undefined, settings)
    if (action.merge && !report.attach) counts.grouped++
    if (action.pending) counts.merge++
    if (action.related && !report.separate) counts.scenario++
    if (action.reason === 'Conflicting reports') counts.conflict++
    counts.recipient += report.routing?.centers.filter((c) => c.p >= settings.recipient / 100).length ?? 0
  }
  return counts
}

export function AppliedPolicy({ settings }: { settings: Settings }) {
  const { t } = useLanguage()
  return (
    <details className="text-xs">
      <summary className="flex items-center gap-1 font-medium">
        {t('Policy at arrival')} · <bdi>v{settings.version}</bdi>
        <CaretDown size={14} />
      </summary>
      {!settings.adapt && <p>{t('Learning disabled')}</p>}
      {settings.instruction && (
        <p className="mt-2" dir="auto">
          {settings.instruction}
        </p>
      )}
      <dl className="mt-2 grid grid-cols-[1fr_auto] gap-y-1 text-zinc-600">
        {controls.map(([key, name]) => (
          <div key={key} className="contents">
            <dt>{t(name)}</dt>
            <dd dir="ltr">{settings[key]}%</dd>
          </div>
        ))}
      </dl>
    </details>
  )
}

type Props = {
  journal: Journal
  reviewed: Record<string, boolean>
  defaults: Settings
  current: Settings
  reports: Report[]
  replay: boolean
  apply: (settings: Settings) => boolean
}

export function PolicyButton(props: Props) {
  const { t } = useLanguage()
  const [open, setOpen] = useState(false)
  const version = props.current.version
  return (
    <>
      <button
        className="policy-button"
        aria-haspopup="dialog"
        title={t('Decision policy')}
        aria-label={t('Decision policy')}
        data-edited={version > 1}
        onClick={() => setOpen(true)}
      >
        <SlidersHorizontal size={19} />
        <span className="hidden sm:inline">{t('Policy')}</span>
        {version > 1 && <bdi className="hidden sm:inline">v{version}</bdi>}
      </button>
      {open && <PolicyEditor {...props} close={() => setOpen(false)} />}
    </>
  )
}

function PolicyEditor({
  journal,
  reviewed,
  defaults,
  current,
  reports,
  replay,
  apply,
  close,
}: Props & { close: () => void }) {
  const { t, count, he } = useLanguage()
  const dialog = useRef<HTMLDialogElement>(null)
  const [draft, setDraft] = useState(current)
  useEffect(() => {
    dialog.current!.showModal()
  }, [])
  const recent = reports.slice(-20)
  const { corrections } = journal
  const { groups, owners } = aggregate(reports, reviewed, [], corrections)
  const ctx = { reports, corrections, groups, owners }
  const before = preview(recent, current, ctx)
  const after = preview(recent, draft, ctx)
  const changed =
    draft.instruction !== current.instruction ||
    draft.adapt !== current.adapt ||
    controls.some(([key]) => draft[key] !== current[key])
  const stale = draft.version !== current.version
  return (
    <dialog ref={dialog} className="policy-editor" aria-label={t('Decision policy')} onCancel={close}>
      <div className="flex items-center justify-between gap-3 border-b border-zinc-200 px-5 py-3">
        <h2>
          {t('Decision policy')} <bdi className="text-sm font-medium text-zinc-500">v{current.version}</bdi>
        </h2>
        <IconButton label={t('Close')} icon={<X />} onClick={close} />
      </div>
      <div className="overflow-y-auto px-5 py-4 text-sm">
        <section className="mb-4 grid gap-3 border-b border-zinc-200 pb-4">
          <label>
            {t('Grouping instruction')}
            <select
              value={policies.findIndex((pair) => pair.some((x) => x === draft.instruction))}
              onChange={(e) =>
                setDraft({ ...draft, instruction: policies[Number(e.target.value)][he ? 1 : 0] })
              }
            >
              {[
                'No extra instruction',
                'Track rescue crews separately',
                'Separate medical evacuation',
                'Review contradictions',
              ].map((name, i) => (
                <option key={name} value={i}>
                  {t(name)}
                </option>
              ))}
              <option hidden value={-1}>
                {t('Custom wording')}
              </option>
            </select>
          </label>
          <label>
            {t('Policy text')}
            <textarea
              dir="auto"
              maxLength={240}
              rows={2}
              placeholder={t('Choose a policy or try your own wording')}
              value={draft.instruction}
              onChange={(e) => setDraft({ ...draft, instruction: e.target.value })}
            />
            <small>
              {t(
                'Experimental model trained on these three instructions in Hebrew and English. Other wording may be misread.',
              )}
            </small>
          </label>
          <label className="items-center">
            <input
              type="checkbox"
              className="size-4 accent-teal-700"
              checked={draft.adapt}
              onChange={(e) => setDraft({ ...draft, adapt: e.target.checked })}
            />
            {t('Use learned corrections')}
          </label>
          <History reports={reports} journal={journal} />
        </section>
        <p className="text-zinc-600">
          {t(
            'These minimum scores apply to new reports across all scenarios. At 0%, the winning label is enough.',
          )}{' '}
          {replay && t('Replay uses the original comparisons and scores.')}
        </p>
        <div className="divide-y divide-zinc-100">
          {controls.map(([key, name, hint]) => (
            <label key={key} className="py-3">
              <span className="flex items-center justify-between gap-3">
                {t(name)}
                <bdi className="tabular-nums text-teal-800">{draft[key]}%</bdi>
              </span>
              <input
                type="range"
                min="0"
                max="100"
                value={draft[key]}
                aria-label={t(name)}
                aria-valuetext={draft[key] + '%'}
                onChange={(event) => setDraft({ ...draft, [key]: event.target.valueAsNumber })}
              />
              <small>{t(hint)}</small>
            </label>
          ))}
        </div>
        <div hidden={!recent.length} className="rounded-xl bg-zinc-50 p-3 text-xs">
          <b>
            {t('Preview on recent scores')} · {count(recent.length, 'report')}
          </b>
          <table className="mt-1 w-full tabular-nums">
            <thead>
              <tr>
                <td />
                <th>{t('Current')}</th>
                <th>{t('Draft')}</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row">{t('Automatic grouping')}</th>
                <td>{before.grouped}</td>
                <td className={before.grouped !== after.grouped ? 'font-bold text-teal-800' : ''}>
                  {after.grouped}
                </td>
              </tr>
              {controls.map(([key, , , metric]) => (
                <tr key={key}>
                  <th scope="row">{t(metric)}</th>
                  <td>{before[key]}</td>
                  <td className={before[key] !== after[key] ? 'font-bold text-teal-800' : ''}>
                    {after[key]}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <div className="flex items-center justify-between gap-2 border-t border-zinc-200 px-4 py-3">
        {stale ? (
          <>
            <span role="alert">{t('Policy changed')}</span>
            <Button onClick={() => setDraft(current)}>{t('Reload settings')}</Button>
          </>
        ) : (
          <>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setDraft({ ...defaults, version: current.version })}
            >
              {t('Reset defaults')}
            </Button>
            <Button
              disabled={!changed}
              onClick={() => {
                if (apply(draft)) close()
              }}
            >
              {t('Apply to new reports')}
            </Button>
          </>
        )}
      </div>
    </dialog>
  )
}
