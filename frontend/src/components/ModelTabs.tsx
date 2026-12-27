import { NavLink } from 'react-router-dom'

import { cx } from './ui'

/** The two views under "Model Information". */
export function ModelTabs() {
  return (
    <nav className="mb-8 flex gap-6 border-b border-rule" aria-label="Model information">
      {([['/compare', 'Benchmarks and comparison'], ['/research', 'Architecture and literature']] as const).map(([to, label]) => (
        <NavLink key={to} to={to}
          className={({ isActive }) => cx('nav-link -mb-px py-2.5 text-sm transition-colors duration-200', isActive ? 'font-semibold text-forest' : 'text-muted hover:text-ink')}>
          {label}
        </NavLink>
      ))}
    </nav>
  )
}
