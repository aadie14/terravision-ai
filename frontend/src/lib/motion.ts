import { useEffect, useLayoutEffect, useRef } from 'react'
import { flushSync } from 'react-dom'

import { prefersReducedMotion } from './fresh'

/** Calls `apply(true)` while pointer-following effects are welcome: a real mouse or trackpad, and no wish for reduced
 *  motion. Calls it again when either changes. Without matchMedia nothing is ever switched on. */
export function watchPointerMotion(apply: (on: boolean) => void): () => void {
  if (typeof window.matchMedia !== 'function') {
    apply(false)
    return () => undefined
  }
  const queries = ['(hover: hover) and (pointer: fine)', '(prefers-reduced-motion: no-preference)'].map((q) => window.matchMedia(q))
  const update = () => apply(queries.every((q) => q.matches))
  for (const q of queries) q.addEventListener('change', update)
  update()
  return () => { for (const q of queries) q.removeEventListener('change', update) }
}

const MAX_TILT = 2.6 // degrees
const FOLLOWERS = '.glow, .nav-link, .tilt'

/**
 * Pointer light on buttons, navigation underlines and image cards. One listener for the whole page: it writes the
 * position inside the hovered element to CSS variables, at most once per frame, and the stylesheet does the rest.
 */
export function usePointerEffects(): void {
  useEffect(() => {
    let frame = 0
    let last: PointerEvent | null = null
    let tilted: HTMLElement | null = null
    const release = () => {
      if (tilted) delete tilted.dataset.tilting
      tilted = null
    }
    const apply = () => {
      frame = 0
      const target = last?.target
      if (!last || !(target instanceof Element)) return
      const card = target.closest<HTMLElement>('.tilt')
      if (card !== tilted) release()
      for (let el = target.closest<HTMLElement>(FOLLOWERS); el; el = el.parentElement?.closest<HTMLElement>(FOLLOWERS) ?? null) {
        const box = el.getBoundingClientRect()
        if (!box.width || !box.height) continue
        const x = Math.min(1, Math.max(0, (last.clientX - box.left) / box.width))
        const y = Math.min(1, Math.max(0, (last.clientY - box.top) / box.height))
        el.style.setProperty('--gx', `${(x * 100).toFixed(1)}%`)
        el.style.setProperty('--gy', `${(y * 100).toFixed(1)}%`)
        if (el !== card) continue
        el.style.setProperty('--tilt-x', `${((0.5 - y) * 2 * MAX_TILT).toFixed(2)}deg`)
        el.style.setProperty('--tilt-y', `${((x - 0.5) * 2 * MAX_TILT).toFixed(2)}deg`)
        el.dataset.tilting = 'true'
        tilted = el
      }
    }
    const move = (e: PointerEvent) => {
      if (e.pointerType === 'touch') return
      last = e
      frame ||= requestAnimationFrame(apply)
    }
    const stop = () => {
      window.removeEventListener('pointermove', move)
      document.documentElement.removeEventListener('pointerleave', release)
      cancelAnimationFrame(frame)
      frame = 0
      last = null
      release()
    }
    const unwatch = watchPointerMotion((on) => {
      stop()
      if (!on) return
      window.addEventListener('pointermove', move, { passive: true })
      document.documentElement.addEventListener('pointerleave', release)
    })
    return () => { unwatch(); stop() }
  }, [])
}

const canReveal = () => !prefersReducedMotion() && typeof IntersectionObserver === 'function'

/**
 * Plays an entrance the first time an element is scrolled into view: data-reveal goes from "wait" to "play" and the
 * stylesheet describes what that means. Nothing is hidden when motion is reduced or the browser cannot observe.
 */
export function useReveal<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el || !canReveal()) return
    el.dataset.reveal = 'wait'
    const observer = new IntersectionObserver((entries) => {
      if (!entries.some((e) => e.isIntersecting)) return
      el.dataset.reveal = 'play'
      observer.disconnect()
    }, { rootMargin: '0px 0px -8% 0px' })
    observer.observe(el)
    return () => {
      observer.disconnect()
      delete el.dataset.reveal
    }
  }, [])
  return ref
}

export const canCrossfade = () => typeof document.startViewTransition === 'function' && !prefersReducedMotion()

/** Applies a state update while the element named "result-stage" in the stylesheet blends from its old to its new look. */
export function crossfade(update: () => void): void {
  if (!canCrossfade()) return update()
  const transition = document.startViewTransition(() => flushSync(update))
  transition.ready.catch(() => undefined) // a quicker second click skips the first blend; its update still applies
}

const COUNT_MS = 900

/**
 * Counts up to `value` when the element is first seen, and from the old to the new figure when it changes later.
 * React always renders the final text, so the true value is there without motion, off screen and after the last frame.
 */
export function useCountUp<T extends HTMLElement>(value: number, format: (value: number) => string) {
  const ref = useRef<T>(null)
  const shown = useRef<number | null>(null)
  const formatRef = useRef(format)
  useLayoutEffect(() => { formatRef.current = format })
  useLayoutEffect(() => {
    const el = ref.current
    if (!el || !canReveal() || shown.current === value) return
    let frame = 0
    const write = (v: number) => {
      shown.current = v
      el.textContent = formatRef.current(v)
    }
    const start = () => {
      const from = shown.current ?? 0
      const began = performance.now()
      const step = (now: number) => {
        const t = Math.min(1, Math.max(0, (now - began) / COUNT_MS))
        write(t === 1 ? value : from + (value - from) * (1 - (1 - t) ** 3))
        if (t < 1) frame = requestAnimationFrame(step)
      }
      write(from)
      frame = requestAnimationFrame(step)
    }
    const box = el.getBoundingClientRect()
    let observer: IntersectionObserver | undefined
    if (box.height && box.top < window.innerHeight && box.bottom > 0) start() // before the first paint, so nothing flashes
    else {
      observer = new IntersectionObserver((entries) => {
        if (!entries.some((e) => e.isIntersecting)) return
        observer?.disconnect()
        start()
      })
      observer.observe(el)
    }
    return () => {
      observer?.disconnect()
      cancelAnimationFrame(frame)
      el.textContent = formatRef.current(value)
    }
  }, [value])
  return ref
}
