import { useRef, useState } from 'react'
import type { PointerEvent } from 'react'

import { cx } from './ui'

/** Appears once it has fully arrived, so a large image never paints in strips. */
export function SettledImage({ src, alt, className }: { src: string; alt: string; className?: string }) {
  const [loaded, setLoaded] = useState(false)
  return (
    <img src={src} alt={alt} draggable={false} onLoad={() => setLoaded(true)}
      className={cx('transition-opacity duration-300', loaded ? 'opacity-100' : 'opacity-0', className)} />
  )
}

export interface StageImage { src: string; alt: string; label: string; detail?: string }

/** The two dates side by side, as large as the page allows. A linked crosshair marks the same ground position in both. */
export function PairStage({ before, after, pixelated }: { before: StageImage; after: StageImage; pixelated?: boolean }) {
  const root = useRef<HTMLDivElement>(null)
  const track = (e: PointerEvent<HTMLElement>) => {
    const box = e.currentTarget.getBoundingClientRect()
    const style = root.current?.style
    if (!style || !box.width || !box.height) return
    style.setProperty('--x', `${((e.clientX - box.left) / box.width) * 100}%`)
    style.setProperty('--y', `${((e.clientY - box.top) / box.height) * 100}%`)
    root.current!.dataset.tracking = 'true'
  }
  return (
    <div ref={root} className="pair-stage grid grid-cols-1 gap-1 overflow-hidden rounded-xl bg-well sm:grid-cols-2"
      onPointerLeave={() => { if (root.current) delete root.current.dataset.tracking }}>
      {[before, after].map((image) => (
        <figure key={image.alt} className="relative overflow-hidden" onPointerMove={track}>
          <SettledImage key={image.src} src={image.src} alt={image.alt} className={cx('block min-h-40 w-full', pixelated && 'pixelated')} />
          <span className="crosshair" aria-hidden />
          <figcaption className="pointer-events-none absolute left-3 top-3 max-w-[calc(100%-1.5rem)] truncate rounded bg-well/80 px-2 py-0.5 text-xs text-ivory">
            {image.label}{image.detail && <span className="text-ivory/75"> · {image.detail}</span>}
          </figcaption>
        </figure>
      ))}
    </div>
  )
}
