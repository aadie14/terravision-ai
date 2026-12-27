import { useEffect, useState } from 'react'

type RGB = readonly [number, number, number]

/** Amber marks detected change in the app. Exported files are drawn by the server and stay red. */
export const CHANGE_RGB: RGB = [226, 146, 28]
export const OUTLINE_RGB: RGB = [255, 243, 214]
const HALO: RGB = [38, 24, 6]
const HALO_ALPHA = 190

/** What marks a changed pixel: brightness in the black-and-white mask, opacity in the transparent layers. */
type Source = 'mask' | 'layer'

/**
 * Tint a change layer. With `halo`, the unchanged pixels that touch a change turn dark, so amber stays readable on
 * bare soil and bright roofs without covering any changed pixel.
 */
export function tintPixels(px: Uint8ClampedArray, width: number, height: number, source: Source, rgb: RGB, halo: boolean): void {
  const n = width * height
  const on = new Uint8Array(n)
  const channel = source === 'mask' ? 0 : 3
  for (let i = 0; i < n; i++) on[i] = px[i * 4 + channel] > 127 ? 1 : 0
  for (let y = 0, i = 0; y < height; y++) {
    for (let x = 0; x < width; x++, i++) {
      const p = i * 4
      const edge = halo && !on[i] && ((x > 0 && on[i - 1]) || (x < width - 1 && on[i + 1]) || (y > 0 && on[i - width]) || (y < height - 1 && on[i + width]))
      const c = edge ? HALO : rgb
      px[p] = c[0]
      px[p + 1] = c[1]
      px[p + 2] = c[2]
      px[p + 3] = on[i] ? 255 : edge ? HALO_ALPHA : 0
    }
  }
}

function tintImage(image: HTMLImageElement, source: Source, rgb: RGB, halo: boolean): Promise<Blob> {
  const canvas = document.createElement('canvas')
  canvas.width = image.naturalWidth
  canvas.height = image.naturalHeight
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  if (!ctx) return Promise.reject(new Error('2D canvas is not available'))
  ctx.drawImage(image, 0, 0)
  const data = ctx.getImageData(0, 0, canvas.width, canvas.height)
  tintPixels(data.data, canvas.width, canvas.height, source, rgb, halo)
  ctx.putImageData(data, 0, 0)
  return new Promise((resolve, reject) => canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('The overlay could not be encoded')))))
}

/**
 * Load a change layer and return it tinted, as an object URL (null while loading). `keep` holds the previous overlay
 * until the next one is ready; use it only while the address keeps pointing at the same analysis.
 */
export function useTintedOverlay(src: string | null, { source = 'mask', rgb = CHANGE_RGB, halo = true, keep = false }:
  { source?: Source; rgb?: RGB; halo?: boolean; keep?: boolean } = {}): { overlay: string | null; failed: boolean } {
  const [ready, setReady] = useState<{ src: string; url: string } | null>(null)
  const [failedSrc, setFailedSrc] = useState<string | null>(null)

  useEffect(() => {
    if (!src) return
    let cancelled = false
    const img = new Image()
    img.src = src
    img.onload = () => {
      if (cancelled) return
      tintImage(img, source, rgb, halo).then(async (blob) => {
        const url = URL.createObjectURL(blob)
        const next = new Image()
        next.src = url
        await next.decode().catch(() => undefined) // decoded first, so swapping overlays never shows an empty frame
        if (cancelled) URL.revokeObjectURL(url)
        else setReady({ src, url })
      }).catch(() => { if (!cancelled) setFailedSrc(src) })
    }
    img.onerror = () => { if (!cancelled) setFailedSrc(src) }
    return () => { cancelled = true }
  }, [src, source, rgb, halo])

  useEffect(() => () => { if (ready) URL.revokeObjectURL(ready.url) }, [ready])

  const usable = src && ready && (keep || ready.src === src)
  return { overlay: usable ? ready.url : null, failed: src !== null && failedSrc === src }
}
