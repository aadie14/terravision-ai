import type { CSSProperties, ReactNode } from 'react'

import { useReveal } from '../lib/motion'
import { Tile } from './Illustrations'

/** Measured on the network itself for one 256 px tile: ml/models/swin_siamese.py, SiameseSwinCD.encode. */
const LEVELS = [
  { y: 104, s: 64, scale: '1/4', shape: '64² × 96', bar: 46 },
  { y: 204, s: 44, scale: '1/8', shape: '32² × 192', bar: 36 },
  { y: 284, s: 30, scale: '1/16', shape: '16² × 384', bar: 28 },
  { y: 350, s: 20, scale: '1/32', shape: '8² × 768', bar: 22 },
]
const T2 = '#7d9b86'
const X = { bar: 200, pair: 408, fuse: 566, decode: 712, merge: 822, head: 884, mask: 1064 }

const wire = (d: string, order: number, color = 'var(--color-forest)') => (
  <g key={d} fill="none" style={{ '--o': order } as CSSProperties}>
    <path className="wire" pathLength={1} d={d} stroke={color} strokeWidth="1.4" />
    <path className="pulse" pathLength={1} d={d} stroke="#e2921c" strokeWidth="2.6" strokeLinecap="round" />
  </g>
)
const down = (x: number, from: number, to: number) => <path d={`M${x} ${from}V${to}M${x - 3.5} ${to - 4}L${x} ${to}L${x + 3.5} ${to - 4}`} fill="none" stroke="var(--color-forest)" strokeWidth="1.2" />
const up = (x: number, from: number, to: number) => <path d={`M${x} ${from}V${to}M${x - 3.5} ${to + 4}L${x} ${to}L${x + 3.5} ${to + 4}`} fill="none" stroke="var(--color-forest)" strokeWidth="1.2" />

function Diagram() {
  const node = (stage: number, children: ReactNode) => <g className={`node part-${stage}`} style={{ '--o': stage } as CSSProperties}>{children}</g>
  const small = { fontSize: 12.5, fill: 'var(--color-muted)' }
  return (
    <svg viewBox="0 0 1190 408" className="arch-svg h-auto w-full" role="img" fontFamily="var(--font-sans)"
      aria-label="Architecture: two images pass through one shared Swin encoder, which gives features at four scales. Each scale is fused across the two dates, a decoder combines the scales from coarse to fine, and a threshold gives the change mask.">
      {/* connections first, so the nodes cover their ends */}
      <g className="part-1">{wire(`M104 100C150 100 150 97 ${X.bar} 97`, 1)}{wire(`M104 262C168 262 142 113 ${X.bar} 113`, 1, T2)}</g>
      <g className="part-2">{LEVELS.map((l) => wire(`M${X.bar + 90} ${l.y}H${X.pair - l.s / 2 - 8}`, 2))}</g>
      <g className="part-3">{LEVELS.map((l) => wire(`M${X.pair + l.s / 2 + 8} ${l.y}H${X.fuse - 24}`, 3))}</g>
      <g className="part-4">{LEVELS.map((l) => wire(`M${X.fuse + 24} ${l.y}H${X.decode - l.s / 2}`, 4))}</g>
      <g className="part-5">{LEVELS.map((l) => wire(`M${X.decode + l.s / 2} ${l.y}H${X.merge}`, 5))}{wire(`M${X.merge + 18} 204H${X.head}`, 5)}</g>
      <g className="part-6">{wire(`M${X.head + 62} 204H${X.mask}`, 6)}</g>

      {node(1, <>
        <Tile x={0} y={48} size={104} kind="before" /><Tile x={0} y={210} size={104} kind="after" />
        <text x="0" y="38" fontSize="14" fontWeight="600" fill="var(--color-ink)">T1 · before</text>
        <text x="0" y="200" fontSize="14" fontWeight="600" fill="var(--color-ink)">T2 · after</text>
        <text x="0" y="334" {...small}>256 × 256 px tiles</text>
      </>)}

      {node(2, <>
        <rect x={X.bar - 18} y="48" width="126" height="330" rx="3" fill="var(--color-paper)" stroke="var(--color-forest)" strokeWidth="1.4" />
        <text x={X.bar + 45} y="38" textAnchor="middle" fontSize="14" fontWeight="600" fill="var(--color-ink)">Swin-V2-T</text>
        {LEVELS.map((l, i) => (
          <g key={l.scale}>
            <rect x={X.bar} y={l.y - l.bar / 2} width="90" height={l.bar} rx="2" fill="var(--color-forest)" fillOpacity={0.94 - i * 0.12} />
            <text x={X.bar + 45} y={l.y + 4.5} textAnchor="middle" fontSize="12.5" fill="var(--color-ivory)">Stage {i + 1}</text>
            {i < 3 && down(X.bar + 45, l.y + l.bar / 2 + 4, LEVELS[i + 1].y - LEVELS[i + 1].bar / 2 - 4)}
          </g>
        ))}
        <text x={X.bar + 45} y="397" textAnchor="middle" {...small}>one set of weights, both dates</text>
      </>)}

      {node(3, LEVELS.map((l) => (
        <g key={l.scale}>
          <rect x={X.pair - l.s / 2 - 6} y={l.y - l.s / 2 - 4} width={l.s} height={l.s} fill="var(--color-sage)" stroke="var(--color-forest)" strokeWidth="1.4" />
          <rect x={X.pair - l.s / 2 + 6} y={l.y - l.s / 2 + 4} width={l.s} height={l.s} fill="var(--color-paper)" fillOpacity="0.88" stroke={T2} strokeWidth="1.4" />
          <text x={X.pair} y={l.y + l.s / 2 + 21} textAnchor="middle" {...small}>{l.shape}</text>
          <text x={X.pair - l.s / 2 - 14} y={l.y - 8} textAnchor="end" {...small}>{l.scale}</text>
        </g>
      )))}

      {node(4, <>
        {LEVELS.map((l) => (
          <g key={l.scale} stroke="var(--color-forest)" strokeWidth="1.4">
            <circle cx={X.fuse - 8} cy={l.y} r="15" fill="var(--color-sage)" /><circle cx={X.fuse + 8} cy={l.y} r="15" fill="var(--color-paper)" fillOpacity="0.7" />
          </g>
        ))}
        <text x={X.fuse} y="397" textAnchor="middle" {...small}>F1, F2 and |F1 − F2|</text>
      </>)}

      {node(5, <>
        {LEVELS.map((l, i) => (
          <g key={l.scale}>
            <rect x={X.decode - l.s / 2} y={l.y - l.s / 2} width={l.s} height={l.s} fill="var(--color-sage)" stroke="var(--color-forest)" strokeWidth="1.4" />
            {i < 3 && up(X.decode, LEVELS[i + 1].y - LEVELS[i + 1].s / 2 - 3, l.y + l.s / 2 + 4)}
            {i < 3 && <text x={X.decode + 9} y={(LEVELS[i + 1].y - LEVELS[i + 1].s / 2 + l.y + l.s / 2) / 2 + 5} {...small}>×2, add</text>}
          </g>
        ))}
        <rect x={X.merge} y="72" width="18" height="290" rx="2" fill="var(--color-forest)" />
        <rect x={X.head} y="176" width="62" height="56" rx="2" fill="var(--color-paper)" stroke="var(--color-forest)" strokeWidth="1.4" />
        <text x={X.head + 31} y="200" textAnchor="middle" fontSize="13" fontWeight="600" fill="var(--color-ink)">Head</text>
        <text x={X.head + 31} y="218" textAnchor="middle" {...small}>2 conv</text>
        <text x={X.decode + 40} y="397" textAnchor="middle" {...small}>combined at 1/4</text>
      </>)}

      {node(6, <>
        <text x={(X.head + 62 + X.mask) / 2} y="194" textAnchor="middle" {...small}>upsample ×4</text>
        <text x={(X.head + 62 + X.mask) / 2} y="223" textAnchor="middle" {...small}>sigmoid</text>
        <text x={(X.head + 62 + X.mask) / 2} y="240" textAnchor="middle" {...small}>threshold</text>
        <Tile x={X.mask} y={141} size={126} kind="mask" />
        <text x={X.mask} y="131" fontSize="14" fontWeight="600" fill="var(--color-ink)">Change mask</text>
        <text x={X.mask} y="289" {...small}>1 value per pixel</text>
      </>)}
    </svg>
  )
}

const LINE = { fill: 'none', stroke: 'var(--color-forest)', strokeWidth: 1.5 } as const
const SAGE = 'var(--color-sage)'
const box = (x: number, y: number, s: number, fill = SAGE) => <rect key={`${x}-${y}`} x={x} y={y} width={s} height={s} {...LINE} fill={fill} />

/** The small drawing of each stage replaces the large one on narrow screens, where its labels would be unreadable. */
const STAGES: [string, string, ReactNode][] = [
  ['Image pair', 'T1 and T2 are co-registered RGB images, normalised and cut into 256×256 tiles.',
    <><Tile x={4} y={6} size={40} kind="before" /><Tile x={52} y={18} size={40} kind="after" /></>],
  ['Shared encoder', 'One Swin-V2-T reads both dates with the same weights, so equal ground gives comparable features.',
    <><rect x="22" y="6" width="56" height="52" {...LINE} fill="var(--color-paper)" />{[0, 1, 2, 3].map((i) => <rect key={i} x="30" y={11 + i * 12} width="40" height={9 - i} fill="var(--color-forest)" fillOpacity={0.94 - i * 0.12} />)}</>],
  ['Multi-scale features', 'Four feature maps per date, from fine detail at 1/4 of the resolution to wide context at 1/32.',
    <>{box(4, 14, 34)}{box(42, 26, 22)}{box(68, 34, 14)}{box(86, 40, 8)}</>],
  ['Temporal fusion', 'At every scale the two dates and their difference |F1 − F2| are joined, then pass 1×1 and 3×3 convolutions.',
    <><circle cx="38" cy="32" r="19" {...LINE} fill={SAGE} fillOpacity="0.8" /><circle cx="60" cy="32" r="19" {...LINE} fill={SAGE} fillOpacity="0.8" /></>],
  ['Change decoder', 'An FPN enlarges coarse scales and adds them to finer ones, combines all four at 1/4 resolution, and two convolutions predict change.',
    <>{box(4, 40, 8)}{box(16, 34, 14)}{box(34, 26, 22)}{box(60, 14, 34)}</>],
  ['Binary change mask', 'A sigmoid gives a probability per pixel, overlapping tiles are blended, and a threshold chosen on validation data makes the mask.',
    <Tile key="mask" x={22} y={4} size={56} kind="mask" />],
]

export function Architecture() {
  return (
    <div className="arch">
      <figure ref={useReveal<HTMLElement>()} className="arch-figure surface plate hidden px-8 pb-5 pt-7 lg:block">
        <Diagram />
        <figcaption className="mt-4 border-t border-rule pt-3 text-xs text-muted">
          Structure of the Siamese Swin Transformer for one tile; sizes are height² × channels. A drawing, not live network activity. The landscape is illustrative.
        </figcaption>
      </figure>
      <ol className="grid gap-x-6 gap-y-8 sm:grid-cols-2 lg:mt-9 lg:grid-cols-3 2xl:grid-cols-6">
        {STAGES.map(([step, detail, glyph], i) => <Stage key={step} step={step} detail={detail} glyph={glyph} index={i} />)}
      </ol>
    </div>
  )
}

/** Each stage waits for its own turn on screen: on a phone they are read one below the other. */
function Stage({ step, detail, glyph, index }: { step: string; detail: string; glyph: ReactNode; index: number }) {
  return (
    <li ref={useReveal<HTMLLIElement>()} className="stage pt-4" style={{ '--i': index } as CSSProperties}>
      <svg viewBox="0 0 100 64" className="mb-4 h-20 w-auto lg:hidden" aria-hidden>{glyph}</svg>
      <h3 className="flex gap-2.5 font-serif text-lg font-semibold leading-snug text-ink"><span className="tabular font-normal text-muted">{index + 1}</span>{step}</h3>
      <p className="mt-1.5 text-sm leading-relaxed text-soft">{detail}</p>
    </li>
  )
}
