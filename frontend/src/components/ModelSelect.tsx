import { useState } from 'react'

import { DOMAIN_SHORT, params, pct } from '../lib/format'
import type { Domain, ModelInfo } from '../lib/types'
import { cx, Tag } from './ui'

/** Radio list of models. Models without a trained checkpoint are shown but cannot be selected. */
export function ModelSelect({ models, value, onChange, imagery }: {
  models: ModelInfo[]
  value: string
  onChange: (key: string) => void
  /** Kind of imagery chosen, when known: models trained on something else are listed on request and say so. */
  imagery?: Domain
}) {
  const [all, setAll] = useState(false)
  const fits = (m: ModelInfo) => !imagery || m.domain === imagery
  const others = models.filter((m) => !fits(m))
  const open = all || !models.some(fits) || others.some((m) => m.key === value)
  return (
    <>
    <div role="radiogroup" aria-label="Change-detection model" className="divide-y divide-rule border-y border-rule">
      {[...models.filter(fits), ...(open ? others : [])].map((model) => {
        const selected = value === model.key
        return (
          <button
            key={model.key}
            type="button"
            role="radio"
            aria-checked={selected}
            disabled={!model.available}
            onClick={() => onChange(model.key)}
            className={cx(
              'flex w-full items-start gap-3 px-2.5 py-3 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-60',
              selected ? 'bg-sage' : 'enabled:hover:bg-sage/50',
            )}
          >
            <span className={cx('mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full border', selected ? 'border-forest' : 'border-control')} aria-hidden>
              {selected && <span className="h-2 w-2 rounded-full bg-forest" />}
            </span>
            <span className="min-w-0 flex-1">
              <span className="block text-sm font-semibold leading-snug text-ink">{model.display_name}</span>
              <span className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted">
                <Tag>{DOMAIN_SHORT[model.domain] ?? model.domain}</Tag>
                <span>{model.family}</span>
                <span>{params(model.parameters)} params</span>
              </span>
              <span className="mt-1 block truncate text-xs text-muted" title={model.architecture}>{model.architecture}</span>
              {model.available && imagery && model.domain !== imagery && (
                <span className="mt-1 block text-xs text-warn">Trained on other imagery than this pair</span>
              )}
              {!model.available && <span className="mt-1 block text-xs text-bad">{model.unavailable_reason ?? 'No trained checkpoint'}</span>}
            </span>
            {model.benchmark?.f1 != null && (
              <span className="shrink-0 text-right">
                <span className="tabular block text-sm font-medium text-ink">{pct(model.benchmark.f1, 1)}</span>
                <span className="block text-[11px] text-muted">test F1</span>
              </span>
            )}
          </button>
        )
      })}
    </div>
    {others.length > 0 && !open && (
      <button type="button" onClick={() => setAll(true)} className="mt-2.5 text-xs text-soft underline underline-offset-4 hover:text-ink">
        Show {others.length} {others.length === 1 ? 'model' : 'models'} for other imagery
      </button>
    )}
    {imagery && open && others.length > 0 && (
      <p className="mt-2.5 text-xs text-muted">
        LEVIR-CD models expect 0.5 m aerial imagery; Sentinel-2 models expect 10 m Sentinel-2 true colour. A mismatch is flagged on the result page.
      </p>
    )}
    </>
  )
}
