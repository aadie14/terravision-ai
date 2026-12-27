import type { CSSProperties, ReactNode } from 'react'

import { cx } from './ui'

/** One placeholder block. `delay` (in steps) staggers the breathing so a page settles from top to bottom. */
export function Bone({ className, delay = 0 }: { className?: string; delay?: number }) {
  return <span className={cx('bone block', className)} style={{ '--step': delay } as CSSProperties} />
}

/** Announces loading once and hides the placeholder shapes from assistive technology. */
export function SkeletonRegion({ label, children, className }: { label: string; children: ReactNode; className?: string }) {
  return (
    <div role="status" className={cx('skeleton', className)}>
      <span className="sr-only">{label}</span>
      <div aria-hidden>{children}</div>
    </div>
  )
}

function Panel({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div className={cx('surface', className)}>
      <div className="border-b border-rule px-5 py-5"><Bone className="h-4 w-40" /></div>
      <div className="p-5">{children}</div>
    </div>
  )
}

const range = (n: number) => Array.from({ length: n }, (_, i) => i)

export function StatBones({ count = 4, className = 'lg:grid-cols-4' }: { count?: number; className?: string }) {
  return (
    <div className={cx('grid grid-cols-2 gap-4', className)}>
      {range(count).map((i) => (
        <div key={i} className="border-t border-rule-strong pb-2 pt-3">
          <Bone className="h-3 w-24" delay={i} />
          <Bone className="mt-3 h-8 w-28" delay={i} />
          <Bone className="mt-2.5 h-3 w-36 max-w-full" delay={i} />
        </div>
      ))}
    </div>
  )
}

export function TableBones({ rows = 6 }: { rows?: number }) {
  return (
    <div className="divide-y divide-rule">
      {range(rows).map((i) => (
        <div key={i} className="flex items-center gap-6 py-3.5">
          <div className="flex-1"><Bone className="h-3.5 w-3/5" delay={i} /><Bone className="mt-2 h-2.5 w-2/5" delay={i} /></div>
          <Bone className="hidden h-3.5 w-36 sm:block" delay={i} />
          <Bone className="h-5 w-20" delay={i} />
          <Bone className="hidden h-3.5 w-24 md:block" delay={i} />
        </div>
      ))}
    </div>
  )
}

export function TableSkeleton({ label }: { label: string }) {
  return <SkeletonRegion label={label}><div className="surface p-5"><TableBones /></div></SkeletonRegion>
}

export function DashboardSkeleton() {
  return (
    <SkeletonRegion label="Loading dashboard…">
      <StatBones />
      <div className="mt-8 grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
        {[0, 1].map((i) => <Panel key={i}><Bone className="h-[26rem] w-full" delay={i + 2} /></Panel>)}
      </div>
      <Panel className="mt-5"><TableBones rows={4} /></Panel>
    </SkeletonRegion>
  )
}

/** Wide working area with a side column: New Analysis and the satellite panel. */
export function WorkspaceSkeleton({ label, tabs = false, pair = false }: { label: string; tabs?: boolean; pair?: boolean }) {
  return (
    <SkeletonRegion label={label}>
      {tabs && <div className="surface mb-6 grid sm:grid-cols-3">{range(3).map((i) => <div key={i} className="px-5 py-3.5"><Bone className="h-9 w-3/4" delay={i} /></div>)}</div>}
      <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_380px]">
        <Panel>
          {pair
            ? <div className="grid gap-1 sm:grid-cols-2"><Bone className="aspect-[6/5]" delay={1} /><Bone className="aspect-[6/5]" delay={2} /></div>
            : <><div className="mb-3 grid gap-2 sm:grid-cols-2"><Bone className="h-9" delay={1} /><Bone className="h-9" delay={1} /></div>
              <Bone className="h-[32.5rem] w-full" delay={2} /></>}
        </Panel>
        <Panel>
          <div className="space-y-5">{range(5).map((i) => <div key={i}><Bone className="h-3 w-28" delay={i + 1} /><Bone className="mt-2 h-9 w-full" delay={i + 1} /></div>)}</div>
        </Panel>
      </div>
    </SkeletonRegion>
  )
}

export function ResultSkeleton() {
  return (
    <SkeletonRegion label="Loading analysis…">
      <Bone className="h-10 w-96 max-w-full" />
      <Bone className="mb-9 mt-4 h-4 w-64" />
      <div className="grid items-start gap-x-8 gap-y-6 xl:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        <Panel><Bone className="mb-3 h-7 w-3/5" delay={1} /><Bone className="aspect-square max-h-[74vh] w-full" delay={2} /></Panel>
        <StatBones count={6} className="" />
      </div>
    </SkeletonRegion>
  )
}

const BARS = [88, 62, 74, 55, 94]

export function BenchmarkSkeleton() {
  return (
    <SkeletonRegion label="Loading evaluation results…">
      <Bone className="mb-4 h-6 w-80 max-w-full" />
      <Panel>
        <div className="flex h-72 items-end justify-around border-b border-rule-strong">
          {BARS.map((h, i) => <span key={i} className="block w-16" style={{ height: `${h}%` }}><Bone className="h-full w-full" delay={i} /></span>)}
        </div>
      </Panel>
      <Panel className="mt-4"><TableBones rows={2} /></Panel>
    </SkeletonRegion>
  )
}

export function ListBones({ rows = 6 }: { rows?: number }) {
  return (
    <div className="space-y-4">
      {range(rows).map((i) => <div key={i} className="flex justify-between gap-6"><Bone className="h-3.5 w-28" delay={i} /><Bone className="h-3.5 w-40" delay={i} /></div>)}
    </div>
  )
}

export function PanelsSkeleton({ label, count = 4 }: { label: string; count?: number }) {
  return (
    <SkeletonRegion label={label}>
      <div className="grid gap-4 lg:grid-cols-2">{range(count).map((i) => <Panel key={i}><ListBones /></Panel>)}</div>
    </SkeletonRegion>
  )
}
