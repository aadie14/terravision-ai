import { Check } from 'lucide-react'
import type { ReactNode } from 'react'

import { changedAreaM2, imageDates } from '../lib/findings'
import { useReveal } from '../lib/motion'
import { area, num, params, pct, seconds } from '../lib/format'
import type { AnalysisResults } from '../lib/types'
import { cx } from './ui'

/** The head of a report: where, when and what was looked at. */
export function Masthead({ data, fresh }: { data: AnalysisResults; fresh: boolean }) {
  const { analysis, results } = data
  const dates = imageDates(data)
  const declared = [analysis.inputs.location?.district, analysis.inputs.location?.state].filter(Boolean).join(', ')
  const place = results.location?.primary_district
    ? [results.location.primary_district, results.location.primary_state].filter(Boolean).join(', ')
    : declared && !results.location ? <>{declared}<span className="block font-sans text-xs text-muted">declared by user</span></>
    : results.georeferenced ? 'Outside the bundled boundaries' : 'Not available from imagery'
  const facts: [string, ReactNode][] = [
    ['Place', place],
    ['Before', dates.t1 ?? 'Date not supplied'],
    ['After', dates.t2 ?? 'Date not supplied'],
    ['Ground covered', results.geospatial ? area(results.geospatial.footprint_area_m2) : 'Not georeferenced'],
    ['Image', `${results.image.width} × ${results.image.height} px`],
  ]
  return (
    <div className="mb-7">
      <span className="scale-rule" aria-hidden />
      <dl className="grid grid-cols-2 gap-x-6 gap-y-4 pt-5 sm:grid-cols-3 lg:grid-cols-[1.5fr_1fr_1fr_1fr_1fr]">
        {facts.map(([k, v]) => <div key={k}><dt className="eyebrow">{k}</dt><dd className="tabular mt-1 font-serif text-lg leading-snug text-ink">{v}</dd></div>)}
      </dl>
      {fresh && (
        <p role="status" className="complete mt-5 flex items-center gap-2.5 border-l-2 border-forest bg-sage/70 px-4 py-2.5 text-sm text-ink">
          <span className="complete-tick flex h-5 w-5 items-center justify-center rounded-full bg-forest text-ivory"><Check className="h-3 w-3" strokeWidth={3} aria-hidden /></span>
          <span><span className="font-semibold">Analysis complete.</span> {num(results.inference.tiles)} tiles in {seconds(results.inference.seconds)} on {results.inference.device.startsWith('cuda') ? 'GPU' : results.inference.device.toUpperCase()}.</span>
        </p>
      )}
    </div>
  )
}

/** A hundred squares, one for each percent of the analysed pixels. */
function ShareGrid({ share, color }: { share: number; color: string }) {
  const filled = Math.min(100, Math.max(0, share * 100))
  return (
    <div ref={useReveal<HTMLDivElement>()} className="share-grid mt-5">
    <svg viewBox="0 0 249 39" className="w-full" aria-hidden>
      {Array.from({ length: 100 }, (_, i) => {
        const part = Math.min(1, Math.max(0, filled - i)), x = Math.floor(i / 4) * 10, y = (i % 4) * 10
        return <g key={i}><rect x={x} y={y} width="9" height="9" fill="#dce0d3" />{part > 0 && <rect className="share-cell" x={x} y={y} width={9 * part} height="9" fill={color} />}</g>
      })}
    </svg>
    </div>
  )
}

export function Finding({ data, color, fresh }: { data: AnalysisResults; color: string; fresh: boolean }) {
  const { results } = data
  const stats = results.statistics
  const changed = changedAreaM2(data)
  const dates = imageDates(data)
  const ledger: [string, string, string][] = [
    ['Changed area', changed === null ? 'n/a' : `${(changed / 1e4).toFixed(2)} ha`, changed === null ? 'needs georeferencing or a pixel size' : `${(changed / 1e6).toFixed(4)} km²`],
    ['Detected regions', num(stats.region_count), results.min_region_pixels ? `under ${results.min_region_pixels} px removed` : 'connected areas'],
    ['Mean probability', pct(stats.mean_probability_in_change, 1), 'inside the change; not calibrated'],
  ]
  return (
    <section aria-labelledby="finding" className={cx('finding', fresh && 'arrive')}>
      <h2 id="finding" className="eyebrow">Principal finding</h2>
      <p className="tabular -ml-1 mt-2 font-serif text-[4.75rem] font-medium leading-none tracking-[-0.035em] text-ink sm:text-[6rem]" data-testid="stat-Changed pixels">
        {stats.changed_percent.toFixed(2)}<span className="text-[0.5em] tracking-normal text-muted">%</span>
      </p>
      <p className="mt-4 max-w-xl text-balance font-serif text-xl leading-snug text-soft">
        of the analysed pixels are predicted to have changed{dates.t1 && dates.t2 ? ` between ${dates.t1} and ${dates.t2}` : ' between the two images'}.
      </p>
      <div>
        <ShareGrid share={stats.changed_fraction} color={color} />
        <p className="mt-2 text-xs text-muted">One square is 1% · {num(stats.changed_pixels)} of {num(stats.total_pixels)} pixels</p>
      </div>
      <dl className="mt-7 grid grid-cols-2 border-t border-ink/60 sm:grid-cols-3 sm:divide-x sm:divide-rule">
        {ledger.map(([label, value, hint]) => (
          <div key={label} className="py-3.5 pr-3 sm:px-4 sm:first:pl-0">
            <dt className="eyebrow">{label}</dt>
            <dd><span className="tabular mt-1 block font-serif text-[1.75rem] leading-tight text-ink" data-testid={`stat-${label}`}>{value}</span><span className="mt-1 block text-xs text-muted">{hint}</span></dd>
          </div>
        ))}
      </dl>
      <dl className="border-t border-rule py-3.5">
        <dt className="eyebrow">Model</dt>
        <dd className="mt-1 flex flex-wrap items-baseline gap-x-4 gap-y-1">
          <span className="font-serif text-xl text-ink">{results.model.display_name}</span>
          <span className="tabular text-xs text-muted">{params(results.model.parameters)} parameters · validation F1 {pct(results.model.checkpoint.val_f1, 1)} · threshold {results.threshold.toFixed(2)}</span>
        </dd>
      </dl>
    </section>
  )
}
