import type { ReactNode } from 'react'

import { useReveal } from '../lib/motion'

/** Opens a chapter of a page: a scale bar, a number, a title and what to look for. */
export function SectionHead({ id, number, title, children }: { id?: string; number?: number; title: string; children?: ReactNode }) {
  return (
    <div ref={useReveal<HTMLDivElement>()} className="section-head mb-7">
      <span className="scale-rule" aria-hidden />
      <div className="mt-6 grid gap-x-8 gap-y-2 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)] lg:items-end">
        <h2 id={id} className="flex items-baseline gap-4 font-serif text-3xl font-medium leading-tight tracking-tight text-ink">
          {number !== undefined && <span className="tabular text-lg text-muted" aria-hidden>{String(number).padStart(2, '0')}</span>}
          <span>{title}</span>
        </h2>
        {children && <p className="max-w-2xl text-sm leading-relaxed text-soft">{children}</p>}
      </div>
    </div>
  )
}
