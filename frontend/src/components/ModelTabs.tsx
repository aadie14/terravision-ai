import { NavLink } from 'react-router-dom'

import { cx } from './ui'

/** The two views under "Model Information". */
export function ModelTabs() {
  return (
    <nav className="mb-5 inline-flex rounded-full border border-ink-700 bg-ink-900/70 p-1" aria-label="Model information">
      {([['/compare', 'Benchmarks and comparison'], ['/research', 'Architecture and literature']] as const).map(([to, label]) => (
        <NavLink key={to} to={to}
          className={({ isActive }) => cx('rounded-full px-4 py-1.5 text-sm', isActive ? 'bg-accent-500 font-semibold text-white' : 'text-ink-300 hover:text-ink-100')}>
          {label}
        </NavLink>
      ))}
    </nav>
  )
}
