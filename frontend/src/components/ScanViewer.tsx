import { useState } from 'react'

import { cx } from './ui'

/**
 * The real image pair while the model works on it. Each pass of the line swaps one date for the other. It loops for as
 * long as the server reports the analysis as running and says nothing about how much is done, because that is unknown.
 */
export function ScanViewer({ before, after, width, height, running }: {
  before: string
  after: string
  width: number | null
  height: number | null
  running: boolean
}) {
  const [loaded, setLoaded] = useState(0)
  const ready = loaded >= 2
  const count = () => setLoaded((n) => n + 1)
  return (
    <div className="relative overflow-hidden rounded-xl bg-well" style={{ aspectRatio: width && height ? `${width} / ${height}` : '1' }}>
      <div className={cx('absolute inset-0 transition-opacity duration-300', ready ? 'opacity-100' : 'opacity-0', running && ready && 'scan-run')}>
        <img src={before} alt="Earlier image being analysed" onLoad={count} className="absolute inset-0 h-full w-full" draggable={false} />
        <img src={after} alt="Later image being analysed" onLoad={count} className="scan-after absolute inset-0 h-full w-full" draggable={false} />
        <div className="scan-line scan-pass absolute inset-0" aria-hidden />
      </div>
    </div>
  )
}
