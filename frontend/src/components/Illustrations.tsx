const OLD = [[14, 58, 13, 9], [32, 62, 9, 11], [16, 74, 10, 10], [80, 12, 10, 12]]
const NEW = [[56, 14, 17, 11], [60, 32, 10, 13], [76, 34, 13, 10], [34, 82, 15, 9]]

/** One drawn tile of land, 100 units wide. The mask marks exactly the buildings that the later date adds. */
export function Tile({ x, y, size, kind }: { x: number; y: number; size: number; kind: 'before' | 'after' | 'mask' }) {
  const rects = (list: number[][], fill: string) => list.map(([a, b, w, h]) => <rect key={`${a}-${b}`} x={a} y={b} width={w} height={h} fill={fill} />)
  return (
    <g transform={`translate(${x} ${y}) scale(${size / 100})`}>
      {kind === 'mask' ? <><rect width="100" height="100" fill="var(--color-well)" />{rects(NEW, '#e2921c')}</> : (
        <>
          <rect width="100" height="100" fill="#c9cfb8" />
          <path d="M0 0H48L40 50H0Z" fill="#b3bd9c" />
          <path d="M52 0H100V52L46 50Z" fill={kind === 'after' ? '#d6cfb6' : '#a9b891'} />
          <path d="M48 56L100 58V100H54Z" fill="#8fa383" />
          <path d="M50 0C47 30 42 55 52 100" fill="none" stroke="#f1eddd" strokeWidth="4" />
          <path d="M0 53L100 55" fill="none" stroke="#f1eddd" strokeWidth="3" />
          <path d="M66 100C70 84 84 82 100 70" fill="none" stroke="#7d97a0" strokeWidth="5" />
          {rects(OLD, '#7b6a55')}
          {kind === 'after' && rects(NEW, '#7b6a55')}
        </>
      )}
      <rect width="100" height="100" fill="none" stroke="var(--color-forest)" strokeWidth={150 / size} />
    </g>
  )
}

/** The same 20 m building on the pixel grid of each dataset. The drawing is to scale: one tile is 40 m wide. */
export function PixelScale({ metres }: { metres: 0.5 | 10 }) {
  const cell = metres === 10 ? 25 : 1.25 // 40 m across 100 units
  const lines = Array.from({ length: Math.round(100 / cell) - 1 }, (_, i) => (i + 1) * cell)
  const across = 20 / metres
  return (
    <figure className="flex items-center gap-5">
      <svg viewBox="0 0 100 100" className="h-28 w-28 shrink-0 border border-rule-strong bg-sage" role="img"
        aria-label={`A 20 metre building covers ${across} by ${across} pixels at ${metres} metres per pixel`}>
        <rect x="25" y="25" width="50" height="50" fill="#b98a4a" />
        <path d={lines.map((v) => `M${v} 0V100M0 ${v}H100`).join('')} stroke="var(--color-forest)" strokeWidth={metres === 10 ? 0.8 : 0.16} opacity={metres === 10 ? 0.7 : 0.55} />
      </svg>
      <figcaption>
        <span className="block font-serif text-2xl leading-tight text-ink">{across} × {across} pixels</span>
        <span className="mt-1 block text-xs leading-relaxed text-muted">A 20 m building at {metres} m per pixel, drawn to scale</span>
      </figcaption>
    </figure>
  )
}
