import { ChevronDown } from 'lucide-react'
import type { ReactNode } from 'react'

export function Disclosure({ title, children, open = false, className }: { title: string; children: ReactNode; open?: boolean; className?: string }) {
  return (
    <details open={open} className={`group surface ${className ?? ''}`}>
      <summary className="flex cursor-pointer list-none items-center justify-between px-5 py-3.5 text-sm font-semibold text-ink-100">
        {title}
        <ChevronDown className="h-4 w-4 text-ink-400 transition-transform group-open:rotate-180" aria-hidden />
      </summary>
      <div className="border-t border-ink-700/60 p-5">{children}</div>
    </details>
  )
}
