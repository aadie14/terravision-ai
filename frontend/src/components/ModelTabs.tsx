import { NavLink } from 'react-router-dom'

import { cx } from './ui'

/** The two views under "Model Information". */
export function ModelTabs() {
  return (
    <nav className="mb-5 inline-flex rounded-xl border border-rule bg-paper p-1" aria-label="Model information">
      {([['/compare', 'Benchmarks and comparison'], ['/research', 'Architecture and literature']] as const).map(([to, label]) => (
        <NavLink key={to} to={to}
          className={({ isActive }) => cx('rounded-lg px-4 py-1.5 text-sm', isActive ? 'bg-forest font-semibold text-ivory' : 'text-soft hover:text-ink')}>
          {label}
        </NavLink>
      ))}
    </nav>
  )
}
