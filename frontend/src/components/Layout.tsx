import { Activity, BookOpen, History, LayoutDashboard, Menu, PlusCircle, Settings, X } from 'lucide-react'
import { useState } from 'react'
import { NavLink, Outlet, useLocation } from 'react-router-dom'

import { api } from '../lib/api'
import { useAsync } from '../lib/hooks'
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
      <div className="rounded-lg border border-bad/40 bg-bad/10 px-3 py-2 text-xs text-bad" role="status">
        <div className="flex items-center gap-2 font-medium">
          <span className="h-2 w-2 rounded-full bg-bad" /> Backend offline
        </div>
        <p className="mt-1 text-ink-300">Start the API on port 8000.</p>
      </div>
    )
  }
  if (!data) return <div className="h-14 animate-pulse rounded-lg bg-ink-800" aria-hidden />
  const [health, system] = data
  const gpu = system.compute.device === 'cuda'
  return (
    <div className="flex items-center gap-2 rounded-full border border-ink-700 bg-ink-900/70 px-3 py-1.5 text-xs" role="status"
      title={gpu ? (system.compute.gpu_name ?? 'CUDA GPU') : 'CPU inference'}>
      <span className={cx('h-2 w-2 rounded-full', health.status === 'ok' ? 'bg-ok' : 'bg-warn')} />
      <span className="font-medium text-ink-100">{health.status === 'ok' ? 'System ready' : 'Degraded'}</span>
      <span className="text-ink-500">{gpu ? 'GPU' : 'CPU'}</span>
    </div>
  )
}

export function Layout() {
  const [open, setOpen] = useState(false)
  const { pathname } = useLocation()
  const links = NAV.map(({ to, label, icon: Icon, match }) => {
    const active = match.some((m) => (m === '/' ? pathname === '/' : pathname.startsWith(m)))
    return (
      <NavLink key={to} to={to} onClick={() => setOpen(false)} aria-current={active ? 'page' : undefined}
        className={cx('flex items-center gap-2 rounded-full px-4 py-2 text-sm transition-colors',
          active ? 'bg-accent-500/20 font-semibold text-ink-100 ring-1 ring-accent-400/40' : 'text-ink-300 hover:bg-ink-800 hover:text-ink-100')}>
        <Icon className="h-4 w-4 shrink-0" aria-hidden />
        {label}
      </NavLink>
    )
  })
  return (
    <div className="flex h-full flex-col">
      <header className="border-b border-ink-700/60 bg-ink-950/70 backdrop-blur">
        <div className="mx-auto flex max-w-[1520px] items-center gap-4 px-4 py-3 sm:px-6 lg:px-8">
          <NavLink to="/" className="flex shrink-0 items-center gap-3">
            <span className="flex h-10 w-10 items-center justify-center rounded-2xl bg-gradient-to-br from-accent-400 to-cyan-400 text-ink-950">
              <Activity className="h-5 w-5" aria-hidden />
            </span>
            <span>
              <span className="block text-base font-semibold leading-tight text-ink-100">TerraVision AI</span>
              <span className="block text-[11px] uppercase tracking-[0.18em] text-ink-500">India change intelligence</span>
            </span>
          </NavLink>
          <nav className="ml-4 hidden items-center gap-1 lg:flex" aria-label="Primary">{links}</nav>
          <div className="ml-auto hidden sm:block"><BackendStatus /></div>
          <button type="button" className="ml-auto text-ink-200 sm:ml-0 lg:hidden" aria-label={open ? 'Close navigation' : 'Open navigation'} onClick={() => setOpen((v) => !v)}>
            {open ? <X className="h-5 w-5" aria-hidden /> : <Menu className="h-5 w-5" aria-hidden />}
          </button>
        </div>
        {open && <nav className="flex flex-col gap-1 px-4 pb-3 lg:hidden" aria-label="Primary mobile">{links}</nav>}
      </header>
      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto max-w-[1520px] px-4 py-8 sm:px-6 lg:px-8">
          <Outlet />
        </div>
      </main>
    </div>
  )
}
