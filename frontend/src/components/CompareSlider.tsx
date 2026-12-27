import { useEffect, useLayoutEffect, useRef, useState } from 'react'

import { prefersReducedMotion } from '../lib/fresh'
import { cx } from './ui'

const GLIDE_MS = 900
const REVEAL_DELAY_MS = 750
const REVEAL_MS = 1100
const EASE = 'cubic-bezier(0.6, 0, 0.2, 1)'
const STOPS = [[100, 'Before'], [50, 'Split'], [0, 'After']] as const

/** 80rem is where the results page puts the imagery beside the figures, at the top of the page. */
const waitsForView = () => typeof IntersectionObserver === 'function' && !window.matchMedia?.('(min-width: 80rem)').matches

/**
 * Before/after reveal slider. Keyboard accessible through the native range input.
 *
 * `intro` plays once for a new result: the divider glides in from the edge, then the predicted change is uncovered
 * from top to bottom. It starts when the images are decoded (`introReady`), and any interaction ends it at once.
 * On a narrow screen, where the imagery lies below the figures, it also waits until the images are scrolled into view.
 */
export function CompareSlider({ before, after, beforeLabel = 'T1 · before', afterLabel = 'T2 · after', overlay, intro = false, introReady = true, onIntroEnd }: {
  before: string
  after: string
  beforeLabel?: string
  afterLabel?: string
  overlay?: { src: string; opacity: number } | null
  intro?: boolean
  introReady?: boolean
  onIntroEnd?: () => void
}) {
  const [position, setPosition] = useState(50)
  const [glide, setGlide] = useState(false)
  const [decoded, setDecoded] = useState(false)
  const [seen, setSeen] = useState(() => !waitsForView())
  const frame = useRef<HTMLDivElement>(null)
  const beforeImg = useRef<HTMLImageElement>(null)
  const afterImg = useRef<HTMLImageElement>(null)
  const mask = useRef<HTMLDivElement>(null)
  const sweep = useRef<HTMLDivElement>(null)
  const divider = useRef<HTMLDivElement>(null)
  const end = useRef(onIntroEnd)
  useEffect(() => { end.current = onIntroEnd })

  const playing = intro && decoded && seen
  const shown = intro && !playing ? 100 : position // hold on the earlier image until everything can move together

  useEffect(() => {
    if (!intro || !introReady) return
    if (prefersReducedMotion()) {
      end.current?.()
      return
    }
    let cancelled = false
    void Promise.allSettled([beforeImg.current, afterImg.current, mask.current?.querySelector('img')].map((img) => img?.decode()))
      .then(() => { if (!cancelled) setDecoded(true) })
    return () => { cancelled = true }
  }, [intro, introReady])

  useEffect(() => {
    if (!intro || seen) return
    // the images must have come well into the screen; an edge peeping in at the bottom is not enough
    const observer = new IntersectionObserver((entries) => {
      if (!entries.some((e) => e.isIntersecting)) return
      setSeen(true)
    }, { rootMargin: '0px 0px -45% 0px' })
    if (frame.current) observer.observe(frame.current)
    return () => observer.disconnect()
  }, [intro, seen])

  // The inline styles already describe the resting state, so cancelling the animations is all it takes to skip them.
  useLayoutEffect(() => {
    if (!playing) return
    const glideIn = { duration: GLIDE_MS, easing: EASE, fill: 'backwards' } as const
    const reveal = { duration: REVEAL_MS, delay: REVEAL_DELAY_MS, easing: EASE, fill: 'backwards' } as const
    const running = [
      beforeImg.current?.animate([{ clipPath: 'inset(0 0% 0 0)' }, { clipPath: 'inset(0 50% 0 0)' }], glideIn),
      divider.current?.animate([{ transform: 'translateX(100%)' }, { transform: 'translateX(50%)' }], glideIn),
      mask.current?.animate([{ clipPath: 'inset(0 0 100% 0)' }, { clipPath: 'inset(0 0 0% 0)' }], reveal),
    ]
    const line = sweep.current?.animate([
      { transform: 'translateY(-100%)', opacity: 1 },
      { transform: 'translateY(-12%)', opacity: 1, offset: 0.9 },
      { transform: 'translateY(0)', opacity: 0 },
    ], { ...reveal, fill: 'both' })
    if (line) line.onfinish = () => end.current?.()
    else end.current?.()
    return () => { for (const animation of [...running, line]) animation?.cancel() }
  }, [playing])

  const move = (value: number, smooth: boolean) => {
    if (intro) onIntroEnd?.()
    setGlide(smooth)
    setPosition(value)
  }

  return (
    <div>
      <div ref={frame} className={cx('relative select-none overflow-hidden rounded-xl bg-well', glide && 'slider-glide')}>
        <img ref={afterImg} src={after} alt={afterLabel} className="block w-full" draggable={false} />
        <div ref={mask} className="pointer-events-none absolute inset-0" style={intro && !playing ? { visibility: 'hidden' } : undefined}>
          {overlay && <img src={overlay.src} alt="" aria-hidden className="pixelated h-full w-full" style={{ opacity: overlay.opacity }} />}
        </div>
        {playing && <div ref={sweep} className="scan-line pointer-events-none absolute inset-0" aria-hidden />}
        <img
          ref={beforeImg}
          src={before}
          alt={beforeLabel}
          draggable={false}
          className="slider-before absolute inset-0 h-full w-full"
          style={{ clipPath: `inset(0 ${100 - shown}% 0 0)` }}
        />
        <div ref={divider} className="slider-divider pointer-events-none absolute inset-0" style={{ transform: `translateX(${shown}%)` }}>
          <div className="absolute inset-y-0 -left-px w-0.5 bg-paper shadow-[0_0_0_1px_rgb(29_35_31/0.4)]">
            <div className="absolute left-1/2 top-1/2 flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full bg-paper text-xs font-bold text-ink shadow-md">
              ⇆
            </div>
          </div>
        </div>
        <span className={cx('pointer-events-none absolute left-3 top-3 rounded bg-well/80 px-2 py-0.5 text-xs text-ivory transition-opacity duration-300', shown < 8 && 'opacity-0')}>{beforeLabel}</span>
        <span className={cx('pointer-events-none absolute right-3 top-3 rounded bg-well/80 px-2 py-0.5 text-xs text-ivory transition-opacity duration-300', shown > 92 && 'opacity-0')}>{afterLabel}</span>
        <input
          type="range"
          min={0}
          max={100}
          step={0.5}
          value={position}
          onPointerDown={() => { if (intro) onIntroEnd?.() }}
          onChange={(e) => move(Number(e.target.value), false)}
          aria-label="Before / after comparison position"
          className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
        />
      </div>
      <div className="mt-2.5 flex items-center gap-1" role="group" aria-label="Move the comparison">
        {STOPS.map(([value, label]) => (
          <button key={label} type="button" aria-label={`Show ${label.toLowerCase()}`} aria-pressed={position === value} onClick={() => move(value, true)}
            className={cx('rounded-md px-2.5 py-1 text-xs font-medium transition-colors', position === value ? 'bg-sage text-forest' : 'text-muted hover:text-ink')}>
            {label}
          </button>
        ))}
        {intro && <button type="button" onClick={() => onIntroEnd?.()} className="ml-auto px-2.5 py-1 text-xs text-muted underline underline-offset-4 hover:text-ink">Skip animation</button>}
      </div>
    </div>
  )
}
