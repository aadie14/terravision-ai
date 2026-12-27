import { cx } from './ui'

/** The TerraVision mark: contour lines around a summit. `working` draws the lines over and over while something runs. */
export function Mark({ className = 'h-10 w-10', working = false }: { className?: string; working?: boolean }) {
  return (
    <svg viewBox="0 0 40 40" className={cx('mark shrink-0', working && 'mark-working', className)} aria-hidden>
      <rect width="40" height="40" rx="3" fill="var(--color-forest)" />
      <g fill="none" stroke="var(--color-ivory)" strokeWidth="1.5">
        <path pathLength={1} d="M6 22c0-8 6-15 15-15 8 0 13 5 13 12 0 9-7 14-15 14C11 33 6 29 6 22Z" />
        <path pathLength={1} d="M11.5 22c0-5.5 4-10 9.5-10 5 0 8 3 8 7.5 0 5.5-4.5 8.5-9.5 8.500s-8-2.5-8-6Z" />
      </g>
      <circle cx="20.6" cy="20.6" r="2.6" fill="#e2921c" />
    </svg>
  )
}
