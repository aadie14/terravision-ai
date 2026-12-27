import { Minus, Plus, RotateCcw } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

import { cx } from './ui'

export interface Layer { key: string; label: string; src: string; on?: boolean; opacity?: number; /** uncovered from top to bottom */ wipe?: boolean }

/** Every layer has the same pixel grid, so stacking them keeps one spatial extent. Zoom with the wheel or buttons, drag to pan. */
export function LayerViewer({ before, after, layers }: { before: string; after: string; layers: Layer[] }) {
  const [base, setBase] = useState<'before' | 'after'>('after')
  const [on, setOn] = useState<Record<string, boolean>>(() => Object.fromEntries(layers.map((l) => [l.key, Boolean(l.on)])))
  const [view, setView] = useState({ zoom: 1, x: 0, y: 0 })
  const drag = useRef<{ x: number; y: number } | null>(null)
  const frame = useRef<HTMLDivElement>(null)

  const clamp = (zoom: number, x: number, y: number) => {
    const box = frame.current
    const maxX = box ? box.clientWidth * (zoom - 1) : 0
    const maxY = box ? box.clientHeight * (zoom - 1) : 0
    return { zoom, x: Math.min(0, Math.max(-maxX, x)), y: Math.min(0, Math.max(-maxY, y)) }
  }
  const zoomBy = (factor: number, cx0?: number, cy0?: number) =>
    setView((v) => {
      const box = frame.current
      const px = cx0 ?? (box?.clientWidth ?? 0) / 2
      const py = cy0 ?? (box?.clientHeight ?? 0) / 2
      const zoom = Math.min(12, Math.max(1, v.zoom * factor))
      return clamp(zoom, px - ((px - v.x) / v.zoom) * zoom, py - ((py - v.y) / v.zoom) * zoom)
    })

  useEffect(() => {
    const box = frame.current
    if (!box) return
    const wheel = (e: WheelEvent) => {
      e.preventDefault()
      const rect = box.getBoundingClientRect()
      zoomBy(e.deltaY < 0 ? 1.25 : 0.8, e.clientX - rect.left, e.clientY - rect.top)
    }
    box.addEventListener('wheel', wheel, { passive: false })
    return () => box.removeEventListener('wheel', wheel)
  })

  const button = 'rounded-md border border-rule-strong p-1.5 text-soft hover:border-forest'
  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-soft">
        <label className="flex items-center gap-1.5">
          Base image
          <select aria-label="Base image" value={base} onChange={(e) => setBase(e.target.value as 'before' | 'after')}
            className="rounded-md border border-control bg-paper px-2 py-1">
            <option value="before">Before</option>
            <option value="after">After</option>
          </select>
        </label>
        {layers.map((l) => (
          <label key={l.key} className="flex cursor-pointer items-center gap-1.5">
            <input type="checkbox" className="accent-forest" checked={Boolean(on[l.key])}
              onChange={(e) => setOn((s) => ({ ...s, [l.key]: e.target.checked }))} />
            {l.label}
          </label>
        ))}
        <span className="ml-auto flex items-center gap-1.5">
          <button type="button" className={button} aria-label="Zoom out" onClick={() => zoomBy(0.8)}><Minus className="h-3.5 w-3.5" /></button>
          <span className="tabular w-10 text-center">{view.zoom.toFixed(1)}×</span>
          <button type="button" className={button} aria-label="Zoom in" onClick={() => zoomBy(1.25)}><Plus className="h-3.5 w-3.5" /></button>
          <button type="button" className={button} aria-label="Reset view" onClick={() => setView({ zoom: 1, x: 0, y: 0 })}><RotateCcw className="h-3.5 w-3.5" /></button>
        </span>
      </div>
      <div ref={frame} className={cx('relative overflow-hidden rounded-xl bg-well', view.zoom > 1 && 'cursor-grab')}
        onPointerDown={(e) => { drag.current = { x: e.clientX - view.x, y: e.clientY - view.y }; e.currentTarget.setPointerCapture(e.pointerId) }}
        onPointerMove={(e) => { if (drag.current) setView(clamp(view.zoom, e.clientX - drag.current.x, e.clientY - drag.current.y)) }}
        onPointerUp={() => { drag.current = null }}>
        <div className="relative origin-top-left" style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.zoom})` }}>
          <img src={after} alt="after image" aria-hidden={base === 'before'} className="block w-full" draggable={false} />
          <img src={before} alt="before image" aria-hidden={base === 'after'} draggable={false}
            className={cx('absolute inset-0 h-full w-full transition-opacity duration-500', base === 'before' ? 'opacity-100' : 'opacity-0')} />
          {layers.filter((l) => on[l.key] && l.src).map((l) => (
            <img key={l.key} src={l.src} alt={l.label} draggable={false} className={cx(l.wipe ? 'layer-wipe' : 'fade-in', 'pixelated absolute inset-0 h-full w-full')}
              style={{ opacity: l.opacity ?? 1 }} />
          ))}
        </div>
      </div>
      <p className="mt-1.5 text-xs text-subtle">Layers share one pixel grid. Scroll to zoom, drag to pan.</p>
    </div>
  )
}
