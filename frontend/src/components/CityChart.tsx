import type { CSSProperties } from 'react'

import { FAMILY_COLORS, pct } from '../lib/format'
import type { BenchmarkModel } from '../lib/types'
import { Reveal } from './motion'

const NAMES: Record<string, string> = { lasvegas: 'Las Vegas', milano: 'Milan', rio: 'Rio de Janeiro', saclay_w: 'Saclay (west)', brasilia: 'Brasília' }
const cityName = (key: string) => NAMES[key] ?? key.charAt(0).toUpperCase() + key.slice(1)

/** F1 per test city, one dot per model. A table underneath the drawing, so every value is also there as text. */
export function CityChart({ models }: { models: BenchmarkModel[] }) {
  const transformer = models.find((m) => m.family === 'transformer')
  const cnn = models.find((m) => m.family === 'cnn')
  if (!transformer?.per_city?.length || !cnn?.per_city?.length) return null
  const rows = transformer.per_city
    .map((c) => ({ city: c.city, truth: c.changed_fraction_truth, t: c.f1, c: cnn.per_city!.find((x) => x.city === c.city)?.f1 ?? null }))
    .sort((a, b) => (b.t ?? 0) - (a.t ?? 0))
  const dot = (value: number | null, color: string) => value !== null && (
    <span className="city-dot absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-paper" style={{ left: `${value * 100}%`, background: color }} />
  )
  return (
    <Reveal>
      <div className="mb-3 flex flex-wrap gap-x-5 gap-y-1 text-xs text-soft" aria-hidden>
        <span className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full" style={{ background: FAMILY_COLORS.transformer }} />Transformer</span>
        <span className="flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-full" style={{ background: FAMILY_COLORS.cnn }} />CNN</span>
      </div>
      <table className="tabular w-full table-fixed text-sm">
        <thead className="eyebrow">
          <tr className="border-b border-rule">
            <th className="w-28 py-2 text-left font-medium sm:w-36">Test city</th>
            <th className="hidden py-2 text-left font-medium sm:table-cell"><span className="flex justify-between font-normal normal-case tracking-normal"><span>0%</span><span>F1, 0 to 100%</span><span>100%</span></span></th>
            <th className="w-24 py-2 text-right font-medium sm:w-28">Transf.</th>
            <th className="w-16 py-2 text-right font-medium sm:w-20">CNN</th>
            <th className="hidden w-40 py-2 text-right font-medium lg:table-cell">Really changed</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r.city} style={{ '--i': i } as CSSProperties} className="city-row border-b border-rule transition-colors duration-150 last:border-0 hover:bg-sage/40">
              <th scope="row" className="py-2 text-left font-medium text-ink">{cityName(r.city)}</th>
              <td className="hidden py-2 sm:table-cell" aria-hidden>
                <span className="relative mx-1.5 block h-4">
                  <span className="absolute inset-x-0 top-1/2 h-px bg-rule-strong" />
                  {r.t !== null && r.c !== null && (
                    <span className="city-gap absolute top-1/2 h-0.5 -translate-y-1/2 bg-control" style={{ left: `${Math.min(r.t, r.c) * 100}%`, width: `${Math.abs(r.t - r.c) * 100}%` }} />
                  )}
                  {dot(r.c, FAMILY_COLORS.cnn)}
                  {dot(r.t, FAMILY_COLORS.transformer)}
                </span>
              </td>
              <td className="py-2 text-right text-ink">{pct(r.t, 1)}</td>
              <td className="py-2 text-right text-soft">{pct(r.c, 1)}</td>
              <td className="hidden py-2 text-right text-muted lg:table-cell">{pct(r.truth, 1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Reveal>
  )
}
