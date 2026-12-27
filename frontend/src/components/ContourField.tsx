import { useEffect, useRef } from 'react'

import { watchPointerMotion } from '../lib/motion'
import { cx } from './ui'

const CELL = 12 // px between height samples
const LEVELS = 11
const LOW = -0.8
const STEP = 1.6 / (LEVELS - 1)
const DRIFT_MS = 100 // the terrain moves a fraction of a pixel per frame, so 10 fps looks continuous
const SPEED = 0.000028
const IDLE_MS = 20_000 // nobody is looking for the drift by then: stop drawing until the pointer moves again

const HILL = 0.3 // height added under the pointer; the full range of the terrain is about 2
const HILL_RADIUS = 210
const LIT_RADIUS = 250
const EASE_MS = 130

/** The field steps back where precision matters or where something else answers the pointer. */
const QUIET = '.leaflet-container, .bg-well, input, select, textarea, [role="dialog"], header'

/** Smooth synthetic terrain: a few incommensurate waves, slowly morphing with t. Roughly -1..1. */
function height(x: number, y: number, t: number): number {
  return (
    0.42 * Math.sin(x * 0.0041 + 1.3 * Math.sin(y * 0.0032 + t) + t * 0.7) +
    0.34 * Math.cos(y * 0.0053 - 0.9 * Math.sin(x * 0.0027 - t * 0.8)) +
    0.24 * Math.sin((x + y) * 0.0036 + 1.1 * Math.cos((x - y) * 0.0022 + t * 1.1))
  )
}

/**
 * Decorative topographic lines behind the page. Under a mouse the terrain rises a little, so the lines bend around the
 * pointer and darken next to it. On touch screens and with reduced motion it is drawn once and then left alone.
 * Everything runs outside React: moving the mouse renders no component.
 */
export function ContourField({ className }: { className?: string }) {
  const root = useRef<HTMLDivElement>(null)
  const surface = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const field = root.current
    const canvas = surface.current
    if (!field || !canvas || typeof window.matchMedia !== 'function') return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const ink = getComputedStyle(canvas).color
    const tone = (alpha: number) => `color-mix(in srgb, ${ink} ${alpha}%, transparent)`

    let width = 0, tall = 0, cols = 0, rows = 0, left = 0, top = 0
    let terrain = new Float32Array(0), grid = new Float32Array(0)
    let base: CanvasGradient | string = ink
    let frame = 0, t = 2, live = false
    let lastFrame = 0, lastDrift = 0, lastInput = 0
    // where the light is, where it is going, and how strong it is (0 to 1)
    const now = { x: 0, y: 0, on: 0 }
    const goal = { x: 0, y: 0, on: 0 }

    const survey = () => {
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) terrain[r * cols + c] = height(c * CELL, r * CELL, t)
    }

    const draw = () => {
      grid.set(terrain)
      const lit = now.on > 0.01
      if (lit) {
        const reach = HILL_RADIUS * 1.5
        const c1 = Math.min(cols - 1, Math.ceil((now.x + reach) / CELL)), r1 = Math.min(rows - 1, Math.ceil((now.y + reach) / CELL))
        for (let r = Math.max(0, Math.floor((now.y - reach) / CELL)); r <= r1; r++) {
          for (let c = Math.max(0, Math.floor((now.x - reach) / CELL)); c <= c1; c++) {
            const d = ((c * CELL - now.x) ** 2 + (r * CELL - now.y) ** 2) / reach ** 2
            if (d < 1) grid[r * cols + c] += HILL * now.on * (1 - d) ** 3
          }
        }
      }

      // Marching squares, one pass over the grid. Every fifth line is an index contour, as on a printed map.
      const thin = new Path2D(), index = new Path2D(), glow = new Path2D()
      const xs = [0, 0, 0, 0], ys = [0, 0, 0, 0]
      for (let r = 0; r < rows - 1; r++) {
        for (let c = 0; c < cols - 1; c++) {
          const i = r * cols + c
          const a = grid[i], b = grid[i + 1], d = grid[i + cols], e = grid[i + cols + 1]
          const first = Math.max(0, Math.ceil((Math.min(a, b, d, e) - LOW) / STEP))
          const last = Math.min(LEVELS - 1, Math.floor((Math.max(a, b, d, e) - LOW) / STEP))
          if (first > last) continue
          const x = c * CELL, y = r * CELL
          const near = lit && Math.abs(x - now.x) < LIT_RADIUS && Math.abs(y - now.y) < LIT_RADIUS
          for (let n = first; n <= last; n++) {
            const level = LOW + n * STEP
            let k = 0
            if (a > level !== b > level) { xs[k] = x + (CELL * (level - a)) / (b - a); ys[k++] = y }
            if (b > level !== e > level) { xs[k] = x + CELL; ys[k++] = y + (CELL * (level - b)) / (e - b) }
            if (d > level !== e > level) { xs[k] = x + (CELL * (level - d)) / (e - d); ys[k++] = y + CELL }
            if (a > level !== d > level) { xs[k] = x; ys[k++] = y + (CELL * (level - a)) / (d - a) }
            for (let p = 0; p + 1 < k; p += 2) {
              const path = n % 5 === 0 ? index : thin
              path.moveTo(xs[p], ys[p])
              path.lineTo(xs[p + 1], ys[p + 1])
              if (near) { glow.moveTo(xs[p], ys[p]); glow.lineTo(xs[p + 1], ys[p + 1]) }
            }
          }
        }
      }
      ctx.clearRect(0, 0, width, tall)
      ctx.lineCap = 'round'
      ctx.strokeStyle = base
      ctx.lineWidth = 0.7
      ctx.stroke(thin)
      ctx.lineWidth = 1.3
      ctx.stroke(index)
      if (lit) {
        const light = ctx.createRadialGradient(now.x, now.y, 0, now.x, now.y, LIT_RADIUS)
        light.addColorStop(0, tone(34 * now.on))
        light.addColorStop(0.45, tone(17 * now.on))
        light.addColorStop(1, tone(0))
        ctx.strokeStyle = light
        ctx.lineWidth = 1
        ctx.stroke(glow)
      }
    }

    const place = () => {
      field.style.setProperty('--field-x', `${now.x.toFixed(1)}px`)
      field.style.setProperty('--field-y', `${now.y.toFixed(1)}px`)
      field.style.setProperty('--field-on', now.on.toFixed(3))
    }

    const tick = (time: number) => {
      frame = 0
      const dt = Math.min(64, time - lastFrame)
      lastFrame = time
      const k = 1 - Math.exp(-dt / EASE_MS)
      const moving = Math.abs(goal.x - now.x) + Math.abs(goal.y - now.y) > 0.4 || Math.abs(goal.on - now.on) > 0.004
      const drift = time - lastDrift >= DRIFT_MS
      if (drift) {
        t += Math.min(time - lastDrift, 2 * DRIFT_MS) * SPEED
        lastDrift = time
        survey()
      }
      if (moving) {
        now.x += (goal.x - now.x) * k
        now.y += (goal.y - now.y) * k
        now.on += (goal.on - now.on) * k
        place()
      }
      if (moving || drift) draw()
      if (moving || time - lastInput < IDLE_MS) wake()
    }
    const wake = () => {
      if (live && !frame && !document.hidden) frame = requestAnimationFrame(tick)
    }

    const move = (e: PointerEvent) => {
      if (e.pointerType === 'touch') return
      const x = e.clientX - left, y = e.clientY - top
      const inside = y >= 0 && y <= tall && !(e.target instanceof Element && e.target.closest(QUIET))
      goal.x = x
      goal.y = y
      goal.on = inside ? 1 : 0
      if (now.on < 0.03) { now.x = x; now.y = y } // appear in place instead of flying in
      lastInput = performance.now()
      wake()
    }
    const leave = () => { goal.on = 0; wake() }

    const resize = () => {
      const box = field.getBoundingClientRect()
      left = box.left
      top = box.top
      width = box.width
      tall = box.height
      const ratio = Math.min(window.devicePixelRatio || 1, 1.5)
      canvas.width = Math.round(width * ratio)
      canvas.height = Math.round(tall * ratio)
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
      cols = Math.ceil(width / CELL) + 1
      rows = Math.ceil(tall / CELL) + 1
      terrain = new Float32Array(cols * rows)
      grid = new Float32Array(cols * rows)
      // faint where text usually starts, clearest in the upper right
      const slope = ctx.createLinearGradient(0, tall, width, 0)
      slope.addColorStop(0, tone(5))
      slope.addColorStop(0.45, tone(10))
      slope.addColorStop(1, tone(30))
      base = slope
      survey()
      draw()
    }
    const observer = new ResizeObserver(resize)
    observer.observe(field)
    resize()

    const visible = () => { lastInput = performance.now(); wake() }
    const stop = () => {
      live = false
      cancelAnimationFrame(frame)
      frame = 0
      window.removeEventListener('pointermove', move)
      document.documentElement.removeEventListener('pointerleave', leave)
      document.removeEventListener('visibilitychange', visible)
    }
    const unwatch = watchPointerMotion((on) => {
      stop()
      if (on) {
        live = true
        window.addEventListener('pointermove', move, { passive: true })
        document.documentElement.addEventListener('pointerleave', leave)
        document.addEventListener('visibilitychange', visible)
        // Draw the light once, too faint to see: the graphics driver prepares it now, not under the first movement
        now.x = width / 2
        now.y = tall / 2
        now.on = 0.02
        place()
        visible()
      } else {
        now.on = goal.on = 0
        place()
        draw()
      }
    })
    return () => {
      unwatch()
      stop()
      observer.disconnect()
    }
  }, [])

  return (
    <div ref={root} aria-hidden data-testid="contour-field" className={cx('contour-field pointer-events-none overflow-hidden', className)}>
      <div className="contour-light" />
      <canvas ref={surface} className="absolute inset-0 h-full w-full text-forest" />
    </div>
  )
}
