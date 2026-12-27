import { useEffect, useRef } from 'react'

const CELL = 14 // px between height samples
const LEVELS = 11
const FRAME_MS = 100 // the terrain moves a fraction of a pixel per frame, so 10 fps looks continuous
const SPEED = 0.000028

/** Smooth synthetic terrain: a few incommensurate waves, slowly morphing with t. Roughly -1..1. */
function height(x: number, y: number, t: number): number {
  return (
    0.42 * Math.sin(x * 0.0041 + 1.3 * Math.sin(y * 0.0032 + t) + t * 0.7) +
    0.34 * Math.cos(y * 0.0053 - 0.9 * Math.sin(x * 0.0027 - t * 0.8)) +
    0.24 * Math.sin((x + y) * 0.0036 + 1.1 * Math.cos((x - y) * 0.0022 + t * 1.1))
  )
}

/** Marching squares: add the segments where one contour level crosses the sampled grid. */
function trace(ctx: CanvasRenderingContext2D, grid: Float32Array, cols: number, rows: number, level: number) {
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const i = r * cols + c
      const a = grid[i] - level, b = grid[i + 1] - level, d = grid[i + cols] - level, e = grid[i + cols + 1] - level
      if ((a > 0) === (b > 0) && (a > 0) === (d > 0) && (a > 0) === (e > 0)) continue
      const x = c * CELL, y = r * CELL
      let pen = false
      const point = (px: number, py: number) => {
        if (pen) ctx.lineTo(px, py)
        else ctx.moveTo(px, py)
        pen = !pen
      }
      if ((a > 0) !== (b > 0)) point(x + (CELL * a) / (a - b), y)
      if ((b > 0) !== (e > 0)) point(x + CELL, y + (CELL * b) / (b - e))
      if ((d > 0) !== (e > 0)) point(x + (CELL * d) / (d - e), y + CELL)
      if ((a > 0) !== (d > 0)) point(x, y + (CELL * a) / (a - d))
    }
  }
}

/** Decorative topographic lines behind the page. Holds still for reduced motion and while the tab is hidden. */
export function ContourField({ className }: { className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = ref.current
    if (!canvas || typeof window.matchMedia !== 'function') return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const still = window.matchMedia('(prefers-reduced-motion: reduce)')
    const color = getComputedStyle(canvas).color
    let cols = 0, rows = 0, grid = new Float32Array(0)
    let frame = 0, last = 0, t = 2

    const draw = () => {
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) grid[r * cols + c] = height(c * CELL, r * CELL, t)
      ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight)
      ctx.strokeStyle = color
      ctx.lineCap = 'round'
      for (let n = 0; n < LEVELS; n++) {
        ctx.beginPath()
        ctx.lineWidth = n % 5 === 0 ? 1.3 : 0.7 // every fifth line is an index contour, as on a printed map
        trace(ctx, grid, cols, rows, -0.8 + (1.6 * n) / (LEVELS - 1))
        ctx.stroke()
      }
    }
    const tick = (now: number) => {
      frame = requestAnimationFrame(tick)
      if (now - last < FRAME_MS) return
      t += Math.min(now - last, 2 * FRAME_MS) * SPEED
      last = now
      draw()
    }
    const run = () => {
      cancelAnimationFrame(frame)
      if (!still.matches && !document.hidden) frame = requestAnimationFrame(tick)
    }
    const resize = () => {
      const ratio = Math.min(window.devicePixelRatio || 1, 2)
      canvas.width = Math.round(canvas.clientWidth * ratio)
      canvas.height = Math.round(canvas.clientHeight * ratio)
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
      cols = Math.ceil(canvas.clientWidth / CELL) + 1
      rows = Math.ceil(canvas.clientHeight / CELL) + 1
      grid = new Float32Array(cols * rows)
      draw()
    }
    const observer = new ResizeObserver(resize)
    observer.observe(canvas)
    resize()
    run()
    still.addEventListener('change', run)
    document.addEventListener('visibilitychange', run)
    return () => {
      cancelAnimationFrame(frame)
      observer.disconnect()
      still.removeEventListener('change', run)
      document.removeEventListener('visibilitychange', run)
    }
  }, [])

  return <canvas ref={ref} aria-hidden className={className} />
}
