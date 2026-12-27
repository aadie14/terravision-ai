import { Check } from 'lucide-react'

import { cx } from './ui'

/** Where the user is in the workflow. Read from the state of the form, so it never claims more than has been done. */
export function Steps({ steps }: { steps: { label: string; done: boolean }[] }) {
  const current = steps.findIndex((s) => !s.done)
  return (
    <ol className="mb-5 flex" aria-label="Analysis steps">
      {steps.map((step, i) => {
        const now = i === current
        return (
          <li key={step.label} aria-current={now ? 'step' : undefined}
            className={cx('flex min-w-0 flex-1 items-center gap-2 border-t-2 pr-2 pt-2.5 text-xs transition-colors duration-300 sm:text-sm',
              step.done ? 'border-forest text-forest' : now ? 'border-ink text-ink' : 'border-rule text-muted')}>
            <span className="tabular flex h-4 w-4 shrink-0 items-center justify-center font-semibold" aria-hidden>
              {step.done ? <Check className="h-4 w-4" /> : i + 1}
            </span>
            <span className={cx('truncate', (now || step.done) && 'font-medium')}>{step.label}</span>
            {step.done && <span className="sr-only">(done)</span>}
          </li>
        )
      })}
    </ol>
  )
}
