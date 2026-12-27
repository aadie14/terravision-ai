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
        <p className="mt-1 text-soft">Start the API on port 8000.</p>
      </div>
    )
  }
  if (!data) return <div className="h-14 animate-pulse rounded-lg bg-sage" aria-hidden />
  const [health, system] = data
  const gpu = system.compute.device === 'cuda'
  return (
    <div className="flex items-center gap-2 rounded-lg border border-rule bg-paper px-3 py-1.5 text-xs" role="status"
      title={gpu ? (system.compute.gpu_name ?? 'CUDA GPU') : 'CPU inference'}>
      <span className={cx('h-2 w-2 rounded-full', health.status === 'ok' ? 'bg-ok' : 'bg-warn')} />
      <span className="font-medium text-ink">{health.status === 'ok' ? 'System ready' : 'Degraded'}</span>
      <span className="text-subtle">{gpu ? 'GPU' : 'CPU'}</span>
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
        className={cx('flex items-center gap-2 rounded-lg px-3.5 py-2 text-sm transition-colors',
          active ? 'bg-sage font-semibold text-forest' : 'text-soft hover:bg-sage/60 hover:text-ink')}>
        <Icon className="h-4 w-4 shrink-0" aria-hidden />
        {label}
      </NavLink>
    )
  })
  return (
    <div className="flex h-full flex-col">
      <header className="border-b border-rule bg-ivory">
        <div className="mx-auto flex max-w-[1520px] items-center gap-4 px-4 py-3 sm:px-6 lg:px-8">
          <NavLink to="/" className="flex shrink-0 items-center gap-3">
            <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-forest text-ivory">
              <Activity className="h-5 w-5" aria-hidden />
            </span>
            <span>
              <span className="block font-serif text-lg font-semibold leading-tight text-ink">TerraVision AI</span>
              <span className="eyebrow block">India change intelligence</span>
            </span>
          </NavLink>
          <nav className="ml-4 hidden items-center gap-1 lg:flex" aria-label="Primary">{links}</nav>
          <div className="ml-auto hidden sm:block"><BackendStatus /></div>
          <button type="button" className="ml-auto text-soft sm:ml-0 lg:hidden" aria-label={open ? 'Close navigation' : 'Open navigation'} onClick={() => setOpen((v) => !v)}>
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
