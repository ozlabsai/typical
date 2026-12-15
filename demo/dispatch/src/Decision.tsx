import { CorrectionPanel, type EditorProps } from './CorrectionPanel'
import { useEffect, useRef, useState } from 'react'
import { CaretDown, X } from '@phosphor-icons/react'
import { useLanguage } from './language'
import { AppliedPolicy } from './Policy'
import { Badge } from './ui/badge-clean'
import { Button } from './ui/button-clean'
import { IconButton } from './ui/icon-button-clean'
import { policy, time, sourceName, type Report, type Score } from './stream'

export function Percent({ p }: { p: number }) {
  return (
    <bdi dir="ltr">{p > 0.999 ? '>99.9%' : p > 0 && p < 0.001 ? '<0.1%' : (100 * p).toFixed(1) + '%'}</bdi>
  )
}

function Recipients({
  routing,
  saved,
  save,
  expanded,
}: {
  expanded: boolean
  routing: NonNullable<Report['routing']>
  saved?: string[]
  save: (ids: string[]) => void
}) {
  const { he } = useLanguage()
  const { centers, threshold, review, usedPrevious } = routing
  const suggested = centers.filter((c) => c.proposed).map((c) => c.id)
  const [selected, setSelected] = useState(saved ?? suggested)
  const changed = centers.some((c) => selected.includes(c.id) !== (saved ?? suggested).includes(c.id))
  const names = centers.filter((c) => selected.includes(c.id)).map((c) => (he ? c.he : c.name))
  return (
    <details open={expanded} className="recipients rounded-xl border border-zinc-200">
      <summary className="flex items-center gap-2 px-4 py-3">
        <span className="min-w-0 flex-1">
          <span className="flex flex-wrap items-center gap-2">
            <b>
              {he ? 'נמענים' : 'Recipients'} · {selected.length}
            </b>
            {changed ? (
              <Badge tone="warning">{he ? 'טרם נשמר' : 'Unsaved'}</Badge>
            ) : saved ? (
              <Badge tone="success">{he ? 'בחירת מפעיל' : 'Operator selection'}</Badge>
            ) : (
              <Badge tone={review ? 'warning' : 'info'}>
                {review ? (he ? 'נדרשת בדיקה' : 'Review suggested') : he ? 'המלצת המודל' : 'Suggested'}
              </Badge>
            )}
          </span>
          <span className="mt-1 block text-zinc-600">
            {names.join(' · ') || (he ? 'ללא נמענים' : 'No recipients')}
          </span>
        </span>
        <CaretDown size={16} />
      </summary>
      <div className="px-4 pb-4">
        <p className="mb-2 text-xs text-zinc-600">
          {he ? 'מודל ניתוב ניסיוני' : 'Experimental router'} · {he ? 'סף המלצה' : 'Suggestion threshold'}{' '}
          <Percent p={threshold} />
          {usedPrevious && (he ? ' · נכללה בחירה קודמת' : ' · Prior selection considered')}
        </p>
        <div className="divide-y divide-zinc-100 border-y border-zinc-100">
          {centers.map((c) => (
            <label key={c.id} className="min-h-11 cursor-pointer items-center py-2">
              <input
                type="checkbox"
                className="size-4 shrink-0 accent-teal-700"
                checked={selected.includes(c.id)}
                onChange={(e) =>
                  setSelected(e.target.checked ? [...selected, c.id] : selected.filter((id) => id !== c.id))
                }
              />
              <span className="flex min-w-0 flex-1 flex-wrap items-center gap-x-2 gap-y-1">
                {he ? c.he : c.name}
                {c.proposed && <Badge tone="info">{he ? 'מומלץ' : 'Suggested'}</Badge>}
                {c.prior && <small>{he ? 'נבחר בעבר' : 'Previously selected'}</small>}
              </span>
              <Percent p={c.p} />
            </label>
          ))}
        </div>
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
          <span className="text-xs text-zinc-600">
            {he ? 'הדמיה בלבד. לא יישלחו הודעות.' : 'Simulation only. No messages are sent.'}
          </span>
          <Button size="sm" disabled={!!saved && !changed} onClick={() => save(selected)}>
            {saved && !changed ? (he ? 'נשמר' : 'Saved') : he ? 'שמירת הבחירה' : 'Save selection'}
          </Button>
        </div>
      </div>
    </details>
  )
}

function Scores({ score, question }: { score: Score; question: string }) {
  const { t } = useLanguage()
  const options = Object.entries(score.distribution!).sort((a, b) => b[1] - a[1])
  return (
    <details className="border-b border-zinc-200">
      <summary className="flex items-center gap-2 py-3">
        <span className="question grow">{t(question)}</span>
        <b>{t(options[0][0])}</b>
        <Percent p={score.p} />
        <CaretDown size={14} />
      </summary>
      <div className="grid gap-2 pb-4 text-xs">
        {options.map(([label, p]) => (
          <div key={label} className="flex items-center gap-3">
            <span className="w-24">{t(label)}</span>
            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-zinc-100">
              <div className="h-full rounded-full bg-teal-600" style={{ width: p * 100 + '%' }} />
            </div>
            <span className="w-14 text-end">
              <Percent p={p} />
            </span>
          </div>
        ))}
      </div>
    </details>
  )
}

export function explain(r: Report, reviewed?: boolean) {
  const action = policy(r, reviewed)
  const override = r.attach || r.separate || reviewed != null
  const grouped = r.attach || action.merge
  const outcome = action.pending ? 'Needs review' : grouped ? 'Grouped' : 'New incident'
  const why = r.missingAnchor
    ? 'The recorded incident is no longer eligible. Replay opened a new timeline.'
    : !override &&
        r.advice &&
        (r.advice.examples.length || r.advice.policy !== r.advice.baseline) &&
        action.reason !== 'Below grouping threshold'
      ? 'The desk used the policy and active feedback shown above.'
      : r.overflow
        ? 'No history fit the context limit. The desk opened a new incident without scoring.'
        : override && r.scores
          ? 'The operator chose the grouping. Model scores are advisory.'
          : !r.scores
            ? 'No open incident here could be compared. The desk opened a new timeline.'
            : action.pending
              ? action.reason === 'Below grouping threshold'
                ? 'The model suggested a match below the grouping threshold. An operator must review it.'
                : 'Continuity was uncertain. A person must decide whether to group these reports.'
              : grouped
                ? 'The model selected the same incident. The desk added this report to its timeline.'
                : 'The model selected a separate incident. The desk opened a new timeline.'
  return { action, outcome, why }
}

export function Decision({
  report: r,
  editor,
  reports,
  reviewed,
  device,
  saveRecipients,
  showRecipients,
  close,
}: {
  report: Report
  editor: EditorProps
  reports: Report[]
  reviewed?: boolean
  device: string
  showRecipients: boolean
  saveRecipients: (id: string, recipients: string[]) => void
  close: () => void
}) {
  const { t, title } = useLanguage()
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    dialog.current!.showModal()
  }, [])
  const { action, outcome, why } = explain(r)
  const reference = reports.find((row) => row.id === r.reference)
  function observation(row: Report) {
    return (
      <div key={row.id} className="grid gap-1">
        <span className="flex gap-2 text-xs text-zinc-500">
          <time>{time(row.minute)}</time>
          {t(sourceName[row.source])} · {t(row.site)}
        </span>
        <p dir="auto" className="report-text">
          {row.text}
        </p>
      </div>
    )
  }
  return (
    <dialog className="decision" ref={dialog} onCancel={close} aria-label={t('Decision details')}>
      <div className="sticky top-0 z-10 flex items-center justify-between border-b border-zinc-200 bg-white px-6 py-3">
        <h2>{t('Decision details')}</h2>
        <IconButton label={t('Close')} icon={<X />} onClick={close} />
      </div>
      <div className="grid gap-5 p-6 text-sm">
        <div className="grid gap-2">
          <h3>{title(r)}</h3>
          {observation(r)}
        </div>
        <CorrectionPanel report={r} reports={reports} editor={editor} />
        {reference && (
          <div className="grid gap-2 rounded-xl bg-blue-50 p-4">
            <h3>
              {t('Report link')} · {title(reference)}
            </h3>
            {observation(reference)}
            <small>
              {t('The exercise desk cited this earlier report. Each site keeps its own incident timeline.')}
            </small>
          </div>
        )}
        {r.routing && (
          <Recipients
            key={r.id + ':' + (r.recipients?.join(',') ?? 'proposed')}
            expanded={showRecipients}
            routing={r.routing}
            saved={r.recipients}
            save={(ids) => saveRecipients(r.id, ids)}
          />
        )}
        <div className="grid gap-2 rounded-xl bg-zinc-50 p-4">
          <h3>{t('Original decision')}</h3>
          {reviewed != null && (
            <p>
              {t('Operator decision')} · {t(reviewed ? 'Grouped' : 'Keep separate')}
            </p>
          )}
          <div className="flex flex-wrap items-center gap-2">
            <Badge tone={action.pending ? 'warning' : 'info'}>{t(outcome)}</Badge>
            {action.related && <Badge>{t('Same scenario')}</Badge>}
            {action.close && <Badge tone="success">{t('Closed')}</Badge>}
            {action.reason && <Badge tone="warning">{t(action.reason)}</Badge>}
          </div>
          <p>{t(why)}</p>
          {action.related && (
            <p>{t('Shared scenario links the two incidents while keeping their timelines separate.')}</p>
          )}
          {action.scenarioBelow && <p>{t('The scenario score was too low to share a card.')}</p>}
          {action.conflictBelow && <p>{t('The conflict score fell below the alert threshold.')}</p>}
          {r.settings && <AppliedPolicy settings={r.settings} />}
          {r.recorded && <small>{t('Replay uses the original comparisons and scores.')}</small>}
          {action.close && <p>{t('A resolution on a matched report closed the incident.')}</p>}
        </div>
        {r.scores && (
          <>
            <div>
              <div className="flex flex-wrap items-center justify-between gap-1">
                <h3>{t('Model scores')}</h3>
                <bdi dir="ltr" className="text-xs text-zinc-500">
                  History ·{' '}
                  {r.recorded
                    ? t('Replay')
                    : (device === 'Replay' ? 'WEBGPU · INT8' : device.toUpperCase()) +
                      ' · ' +
                      r.inferenceMs +
                      ' ms'}
                </bdi>
              </div>
              {r.scores.map((s, i) => (
                <Scores
                  key={i}
                  score={s}
                  question={['Same incident?', 'What changed?', 'Same scenario?'][i]}
                />
              ))}
              <p className="mt-2 text-xs text-zinc-500">
                {t('Expand a question to see all options. High scores can still be wrong.')}
              </p>
            </div>
            <div>
              <h3>
                {t('Compared histories')} · {r.comparisons!.length}
              </h3>
              {r.comparisons!.map(({ prior, label, p }, i) => {
                const rows = prior.map((id) => reports.find((row) => row.id === id)!)
                return (
                  <details key={prior[0]} open={i === 0} className="border-b border-zinc-200">
                    <summary className="comparison flex items-center gap-2 py-3">
                      {i === 0 && <Badge tone="success">{t('Selected')}</Badge>}
                      <b className="min-w-0 flex-1 truncate">{title(rows[0])}</b>
                      {t(label)}{' '}
                      <span className="score">
                        <Percent p={p} />
                      </span>
                      <CaretDown size={14} />
                    </summary>
                    <div className="mb-4 grid gap-3 border-s-2 border-zinc-200 ps-4">
                      {rows.map(observation)}
                    </div>
                  </details>
                )
              })}
            </div>
          </>
        )}
        <details className="rules">
          <summary className="flex items-center gap-2 font-semibold">
            {t('How the desk decides')}
            <CaretDown size={14} />
          </summary>
          <ol className="mt-3 grid list-decimal gap-2 ps-5 text-zinc-600">
            {[
              'Compare up to three recent open incidents at this site within the same scenario. Skip pending reviews. A pinned update compares only its target.',
              'Use up to six recent reports per incident. The model reads source, time, site and text. Older reports are trimmed to fit 1,024 tokens.',
              'Prefer a match, then uncertainty, then separation. Within each tier use the highest score, or the weakest separation. Abstention counts as uncertainty.',
              'Only the selected history is scored for contribution and broader scenario. A shared scenario alone never merges incidents.',
              'Manual grouping takes priority. A matched resolution closes the incident. Uncertainty goes to review. Conflicts meeting the threshold and all priority flags raise alerts.',
            ].map((rule) => (
              <li key={rule}>{t(rule)}</li>
            ))}
          </ol>
        </details>
      </div>
    </dialog>
  )
}
