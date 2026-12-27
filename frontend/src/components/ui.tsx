import { AlertTriangle, Loader2, RefreshCw } from 'lucide-react'
import type { ButtonHTMLAttributes, ReactNode } from 'react'

import type { ApiError } from '../lib/api'
import type { AnalysisStatus } from '../lib/types'

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(' ')
}

export function Card({ children, className, title, action, subtitle }: {
  children: ReactNode
  className?: string
  title?: ReactNode
  subtitle?: ReactNode
  action?: ReactNode
}) {
  return (
    <section className={cx('surface', className)}>
      {(title || action) && (
        <header className="flex items-start justify-between gap-3 border-b border-rule px-5 py-4">
          <div className="min-w-0">
            <h2 className="font-serif text-lg font-semibold leading-snug text-ink">{title}</h2>
            {subtitle && <p className="mt-0.5 text-xs text-muted">{subtitle}</p>}
          </div>
          {action}
        </header>
      )}
      <div className="p-5">{children}</div>
    </section>
  )
}

/** A share of 100% as a thin bar. The number beside it carries the value, so the bar is hidden from screen readers. */
export function Meter({ value, color = 'var(--color-forest)' }: { value: number; color?: string }) {
  return (
    <span className="meter mt-2 block h-1 overflow-hidden rounded-sm bg-sage" aria-hidden>
      <span className="block h-full rounded-sm" style={{ background: color, transform: `scaleX(${Math.min(1, Math.max(0, value))})` }} />
    </span>
  )
}

export function StatCard({ label, value, hint, icon, meter, meterColor, tone = 'default' }: {
  /** 0 to 1: also draw the value as a bar */
  meter?: number | null
  meterColor?: string
  label: string
  value: ReactNode
  hint?: ReactNode
  icon?: ReactNode
  tone?: 'default' | 'ok' | 'bad' | 'accent' | 'warn'
}) {
  const tones = {
    default: 'text-ink',
    ok: 'text-ok',
    bad: 'text-bad',
    accent: 'text-forest',
    warn: 'text-warn',
  }
  return (
    <div className="stat border-t border-ink/60 pb-2 pt-3">
      <div className="eyebrow flex items-center justify-between gap-2">
        <span>{label}</span>
        {icon && <span className="text-subtle">{icon}</span>}
      </div>
      <div className={cx('mt-2 font-serif text-[2rem] font-medium leading-tight tracking-tight', tones[tone])} data-testid={`stat-${label}`}>
        {value}
      </div>
      {meter != null && <Meter value={meter} color={meterColor} />}
      {hint && <div className="mt-1.5 text-xs text-muted">{hint}</div>}
    </div>
  )
}

type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger'

export function Button({ variant = 'secondary', loading, className, children, disabled, ...rest }:
  ButtonHTMLAttributes<HTMLButtonElement> & { variant?: ButtonVariant; loading?: boolean }) {
  const variants: Record<ButtonVariant, string> = {
    primary: 'glow-dark bg-forest text-ivory enabled:hover:bg-forest-deep font-semibold',
    secondary: 'bg-paper text-ink enabled:hover:border-forest enabled:hover:bg-sage/60 border border-rule-strong',
    ghost: 'text-soft hover:bg-sage',
    danger: 'glow-dark bg-bad text-ivory hover:bg-bad/90 font-semibold',
  }
  return (
    <button
      type="button"
      {...rest}
      disabled={disabled || loading}
      className={cx(
        'glow group/btn inline-flex items-center justify-center gap-2 rounded-xl px-4 py-2 text-sm transition-[color,background-color,border-color,translate,scale] duration-200',
        'enabled:active:translate-y-px enabled:active:scale-[0.985]',
        'disabled:cursor-not-allowed disabled:opacity-50',
        variants[variant],
        className,
      )}
    >
      {loading && <Loader2 className="h-4 w-4 animate-spin" aria-hidden />}
      {children}
    </button>
  )
}

/** For short waits inside a card. Whole pages use the placeholders in Skeleton.tsx. */
export function Spinner({ label = 'Loading…' }: { label?: string }) {
  return (
    <div role="status" className="flex items-center justify-center gap-3 py-10 text-sm text-soft">
      <Loader2 className="h-5 w-5 animate-spin text-forest" aria-hidden />
      <span>{label}</span>
    </div>
  )
}

export function EmptyState({ icon, title, children, action }: {
  icon?: ReactNode
  title: string
  children?: ReactNode
  action?: ReactNode
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-rule-strong px-6 py-12 text-center">
      {icon && <div className="mb-3 text-subtle">{icon}</div>}
      <h3 className="font-serif text-xl font-semibold text-ink">{title}</h3>
      {children && <p className="mt-1.5 max-w-md text-sm text-muted">{children}</p>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  )
}

export function ErrorBanner({ error, onRetry, title }: { error: ApiError | string; onRetry?: () => void; title?: string }) {
  const message = typeof error === 'string' ? error : error.message
  const code = typeof error === 'string' ? null : error.code
  return (
    <div role="alert" className="fade-in flex items-start gap-3 rounded-xl border border-bad/40 bg-[color-mix(in_srgb,var(--color-bad)_8%,var(--color-paper))] px-4 py-3 text-sm">
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-bad" aria-hidden />
      <div className="min-w-0 flex-1">
        <p className="font-medium text-ink">{title ?? 'Something went wrong'}</p>
        <p className="mt-0.5 break-words text-soft">{message}</p>
        {code && <p className="mt-1 font-mono text-[11px] text-subtle">{code}</p>}
      </div>
      {onRetry && (
        <Button variant="ghost" onClick={onRetry} className="shrink-0">
          <RefreshCw className="h-4 w-4" aria-hidden /> Retry
        </Button>
      )}
    </div>
  )
}

export function WarningList({ warnings }: { warnings: string[] }) {
  if (!warnings.length) return null
  return (
    <div role="note" className="rounded-xl border border-warn/40 bg-[color-mix(in_srgb,var(--color-warn)_8%,var(--color-paper))] px-4 py-3 text-sm text-soft">
      <div className="mb-1 flex items-center gap-2 font-medium text-warn">
        <AlertTriangle className="h-4 w-4" aria-hidden /> Notes about this analysis
      </div>
      <ul className="list-disc space-y-1 pl-5">
        {warnings.map((w) => (
          <li key={w}>{w}</li>
        ))}
      </ul>
    </div>
  )
}

const STATUS_STYLES: Record<AnalysisStatus, string> = {
  queued: 'border-rule-strong text-soft',
  running: 'border-info/50 text-info',
  completed: 'border-ok/50 text-ok',
  failed: 'border-bad/50 text-bad',
}

export function StatusBadge({ status }: { status: AnalysisStatus }) {
  return (
    <span className={cx('inline-flex items-center gap-1.5 rounded-sm border px-2 py-0.5 text-xs font-medium', STATUS_STYLES[status])}>
      {status === 'running' && <Loader2 className="h-3 w-3 animate-spin" aria-hidden />}
      {status}
    </span>
  )
}

export function Tag({ children, tone = 'default' }: { children: ReactNode; tone?: 'default' | 'accent' | 'warn' }) {
  const tones = {
    default: 'border-rule-strong text-soft',
    accent: 'border-forest/40 text-forest',
    warn: 'border-warn/40 text-warn',
  }
  return <span className={cx('rounded-md border px-1.5 py-0.5 text-[11px] font-medium', tones[tone])}>{children}</span>
}

export function PageHeader({ title, description, actions, eyebrow }: { title: string; eyebrow?: string; description?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
      <div>
        {eyebrow && <p className="eyebrow mb-2.5">{eyebrow}</p>}
        <h1 className="font-serif text-4xl font-medium leading-tight tracking-tight text-ink">{title}</h1>
        {description && <p className="mt-2 max-w-3xl text-[0.9375rem] leading-relaxed text-muted">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  )
}

export function Field({ label, hint, children, htmlFor }: { label: string; hint?: ReactNode; children: ReactNode; htmlFor?: string }) {
  return (
    <div>
      <label htmlFor={htmlFor} className="eyebrow mb-1.5 block">
        {label}
      </label>
      {children}
      {hint && <p className="mt-1 text-xs text-subtle">{hint}</p>}
    </div>
  )
}

export const inputClass =
  'w-full rounded-lg border border-control bg-paper px-3 py-2 text-sm text-ink placeholder:text-subtle transition-colors duration-150 enabled:hover:border-ink focus:border-forest'

export function KeyValue({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[minmax(0,auto)_minmax(0,1fr)] gap-x-4 gap-y-2 text-sm">
      {rows.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="text-muted">{k}</dt>
          <dd className="tabular min-w-0 break-words text-right text-ink">{v}</dd>
        </div>
      ))}
    </dl>
  )
}
