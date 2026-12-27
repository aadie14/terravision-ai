import { BookOpen, History, LayoutDashboard, Menu, PlusCircle, Settings, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'

import { api } from '../lib/api'
import { useAsync } from '../lib/hooks'
import { usePointerEffects } from '../lib/motion'
import { ContourField } from './ContourField'
import { cx } from './ui'

// eslint-disable-next-line react-refresh/only-export-components
export const NAV = [
  { to: '/', label: 'Dashboard', icon: LayoutDashboard, match: ['/'] },
  { to: '/new', label: 'New Analysis', icon: PlusCircle, match: ['/new'] },
  { to: '/history', label: 'Analysis History', icon: History, match: ['/history', '/results'] },
  { to: '/compare', label: 'Model Information', icon: BookOpen, match: ['/compare', '/research'] },
  { to: '/settings', label: 'Settings', icon: Settings, match: ['/settings'] },
]

function BackendStatus() {
  const { data, error } = useAsync(() => Promise.all([api.health(), api.system()]), [], 15000)
  if (error) {
    return (
      <div className="fade-in text-right text-xs" role="status">
        <div className="flex items-center justify-end gap-2 font-medium text-bad">
          <span className="h-2 w-2 rounded-full bg-bad" /> Backend offline
        </div>
        <p className="mt-0.5 text-muted">Start the API on port 8000.</p>
      </div>
    )
  }
  if (!data) return <div className="bone h-4 w-28" aria-hidden />
  const [health, system] = data
  const gpu = system.compute.device === 'cuda'
  return (
    <div className="fade-in flex items-center gap-2 text-xs" role="status"
      title={gpu ? (system.compute.gpu_name ?? 'CUDA GPU') : 'CPU inference'}>
      <span className={cx('h-2 w-2 rounded-full', health.status === 'ok' ? 'bg-ok' : 'bg-warn')} />
      <span className="font-medium text-ink">{health.status === 'ok' ? 'System ready' : 'Degraded'}</span>
      <span className="border-l border-rule-strong pl-2 text-subtle">{gpu ? 'GPU' : 'CPU'}</span>
    </div>
  )
}

/** Three contour lines around a summit. */
function Mark() {
  return (
    <svg viewBox="0 0 40 40" className="h-10 w-10 shrink-0" aria-hidden>
      <rect width="40" height="40" rx="3" fill="var(--color-forest)" />
      <g fill="none" stroke="var(--color-ivory)" strokeWidth="1.5">
        <path d="M6 22c0-8 6-15 15-15 8 0 13 5 13 12 0 9-7 14-15 14C11 33 6 29 6 22Z" />
        <path d="M11.5 22c0-5.5 4-10 9.5-10 5 0 8 3 8 7.5 0 5.5-4.5 8.5-9.5 8.5s-8-2.5-8-6Z" />
        <path d="M17 21c0-2.5 1.800-4.200 4-4.200s3.600 1.200 3.600 3.200c0 2.400-2 3.600-4.100 3.600S17 22.800 17 21Z" />
      </g>
    </svg>
  )
}

export function Layout() {
  const [open, setOpen] = useState(false)
  const { pathname } = useLocation()
  const main = useRef<HTMLElement>(null)
  usePointerEffects()

  // main is the scroll container and outlives the page, so a new page has to start at its top
  useEffect(() => { if (main.current) main.current.scrollTop = 0 }, [pathname])

  const links = (mobile: boolean) => NAV.map(({ to, label, icon: Icon, match }) => {
    const active = match.some((m) => (m === '/' ? pathname === '/' : pathname.startsWith(m)))
    return (
      // not NavLink: it drops aria-current on the other pages of a section, such as /research
      <Link key={to} to={to} onClick={() => setOpen(false)} aria-current={active ? 'page' : undefined}
        className={cx('text-sm transition-colors duration-200', active ? 'text-forest' : 'text-muted hover:text-ink',
          mobile ? cx('flex items-center gap-3 border-l-2 px-4 py-3', active ? 'border-forest bg-sage/60 font-semibold' : 'border-transparent')
            : 'nav-link flex items-center whitespace-nowrap')}>
        {mobile ? <><Icon className="h-4 w-4 shrink-0" aria-hidden />{label}</> : (
          // the hidden bold copy reserves the width, so the row does not shift when a link becomes active
          <span className="grid">
            <span className={cx('col-start-1 row-start-1', active && 'font-semibold')}>{label}</span>
            <span className="invisible col-start-1 row-start-1 font-semibold" aria-hidden>{label}</span>
          </span>
        )}
      </Link>
    )
  })

  return (
    <div className="flex h-full flex-col">
      <header className="relative z-10 border-b border-rule bg-ivory">
        <div className="mx-auto flex h-[4.5rem] max-w-[1520px] items-stretch gap-4 px-4 sm:px-6 lg:px-8">
          <NavLink to="/" className="flex shrink-0 items-center gap-3">
            <Mark />
            <span>
              <span className="block font-serif text-xl font-semibold leading-tight text-ink">TerraVision AI</span>
              <span className="block text-xs text-muted">India change intelligence</span>
            </span>
          </NavLink>
          <nav className="ml-8 hidden items-stretch gap-7 lg:flex" aria-label="Primary">{links(false)}</nav>
          <div className="ml-auto hidden items-center sm:flex"><BackendStatus /></div>
          <button type="button" className="ml-auto self-center p-2 text-soft hover:text-ink sm:ml-0 lg:hidden"
            aria-expanded={open} aria-label={open ? 'Close navigation' : 'Open navigation'} onClick={() => setOpen((v) => !v)}>
            {open ? <X className="h-5 w-5" aria-hidden /> : <Menu className="h-5 w-5" aria-hidden />}
          </button>
        </div>
        {open && <nav className="settle-in flex flex-col border-t border-rule py-2 lg:hidden" aria-label="Primary mobile">{links(true)}</nav>}
      </header>
      <div className="relative min-h-0 flex-1">
      {/* behind the scrolling page, not inside it: the terrain stays put while the content moves over it */}
      <ContourField className="absolute inset-0" />
      <main ref={main} className="relative h-full overflow-y-auto">
        <div key={pathname} className="page-enter relative mx-auto max-w-[1520px] px-4 py-10 sm:px-6 lg:px-8">
          <Outlet />
        </div>
      </main>
      </div>
    </div>
  )
}
