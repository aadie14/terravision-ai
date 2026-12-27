import { ExternalLink } from 'lucide-react'
import type { CSSProperties, ReactNode } from 'react'

import { Card, ErrorBanner, KeyValue, PageHeader, Tag } from '../components/ui'
import { ListBones, SkeletonRegion } from '../components/Skeleton'
import { useReveal } from '../lib/motion'
import references from '../data/references.json'
import { api } from '../lib/api'
import { dateTime, DOMAIN_SHORT, params, pct } from '../lib/format'
import { useAsync } from '../lib/hooks'
import type { ModelInfo } from '../lib/types'

const LINE = { fill: 'none', stroke: 'var(--color-forest)', strokeWidth: 1.5 } as const
const box = (x: number, y: number, s: number, fill = 'var(--color-paper)') => <rect key={`${x}-${y}`} x={x} y={y} width={s} height={s} {...LINE} fill={fill} />
const SAGE = 'var(--color-sage)'

/** Schematic only: sizes show the halving of resolution, not real feature maps. */
const PIPELINE: [string, string, ReactNode][] = [
  ['Two images', 'T1 and T2 are co-registered RGB images, normalised and cut into 256×256 tiles.',
    <>{box(10, 8, 34, SAGE)}{box(28, 22, 34)}</>],
  ['Shared encoder', 'One Swin-V2-T with the same weights reads both dates and gives four feature scales: 1/4, 1/8, 1/16, 1/32.',
    <>{box(4, 14, 34, SAGE)}{box(42, 26, 22, SAGE)}{box(68, 34, 14, SAGE)}{box(86, 40, 8, SAGE)}</>],
  ['Temporal fusion', 'At every scale the two dates and their difference |F1 − F2| are joined, then passed through 1×1 and 3×3 convolutions.',
    <><circle cx="38" cy="32" r="19" {...LINE} fill={SAGE} fillOpacity="0.8" /><circle cx="60" cy="32" r="19" {...LINE} fill={SAGE} fillOpacity="0.8" /></>],
  ['FPN decoder', 'Coarse scales are enlarged and added to finer ones, then all are combined at 1/4 resolution.',
    <>{box(4, 40, 8, SAGE)}{box(16, 34, 14, SAGE)}{box(34, 26, 22, SAGE)}{box(60, 14, 34, SAGE)}</>],
  ['Segmentation head', 'Two convolutions and bilinear upsampling turn the features into one change value per pixel.',
    <>{box(27, 9, 46)}{[0, 1, 2].map((i) => <path key={i} d={`M${38.5 + i * 11.5} 9V55M27 ${20.5 + i * 11.5}H73`} {...LINE} strokeWidth={0.8} />)}</>],
  ['Change mask', 'A sigmoid gives probabilities, tiles are blended where they overlap, and a threshold chosen on validation data makes the mask.',
    <>{box(27, 9, 46)}<path d="M36 20l12-4 7 8-4 9-11 2zM54 38l10-3 3 9-8 5z" fill="rgb(226 146 28)" stroke="#5c3a08" strokeWidth="1" /></>],
]

const DATASETS: { name: string; role: string; rows: [string, string][] }[] = [
  { name: 'LEVIR-CD', role: 'Trains the 0.5 m models', rows: [
    ['Reference', 'Chen & Shi, 2020'],
    ['Imagery', '637 pairs · 1024×1024 px · 0.5 m/pixel'],
    ['Place', 'Texas, USA'],
    ['Split', '445 train / 64 val / 128 test'],
    ['Labels', 'Building change, drawn by hand'],
    ['Changed test pixels', '5.09%'],
    ['Licence', 'Academic use only'],
  ] },
  { name: 'OSCD', role: 'Fine-tunes the Sentinel-2 models', rows: [
    ['Reference', 'Caye Daudt et al., 2018'],
    ['Imagery', '24 city pairs · Sentinel-2 · 10 m/pixel'],
    ['Place', 'Cities worldwide, one Indian (Mumbai, training only)'],
    ['Split', '11 train / 3 val / 10 test cities'],
    ['Labels', 'Urban change'],
    ['Changed test pixels', '5.17%'],
    ['Licence', 'Imagery free and open; citation required'],
  ] },
]

const LIMITS = [
  'Validated on these two datasets only. Other sensors, resolutions and kinds of change, such as deforestation or disaster damage, are untested.',
  'No Indian ground truth was available, so accuracy in India has not been measured.',
  'Tiles never cross a split, and test data was never used for training, early stopping or choosing a threshold.',
]

export function ResearchPage() {
  const { data, error, loading, reload } = useAsync(() => api.models(), [])
  const byYear = [...references].sort((a, b) => a.year - b.year)
  return (
    <>
      <PageHeader
        title="Research & model information"
        description="Vision Transformers for Satellite Land-Use Monitoring — how the models work, what they were trained on, and the literature the design builds on."
      />

      <section aria-labelledby="architecture">
        <h2 id="architecture" className="font-serif text-3xl font-medium text-ink">From two images to one change mask</h2>
        <p className="mt-2 max-w-3xl text-sm leading-relaxed text-soft">The primary model is a Siamese Swin Transformer: both dates pass through the same network with the same weights, so their features can be compared directly.</p>
        <ol className="mt-7 grid gap-x-6 gap-y-8 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-6">
          {PIPELINE.map(([step, detail, glyph], i) => <Stage key={step} step={step} detail={detail} glyph={glyph} index={i} />)}
        </ol>
      </section>

      <section className="mt-16" aria-labelledby="models">
        <h2 id="models" className="font-serif text-3xl font-medium text-ink">Registered models</h2>
        <p className="mb-6 mt-2 text-sm text-soft">Read live from the backend. Each CNN is the baseline for the transformer trained on the same imagery.</p>
        {loading && !data ? <SkeletonRegion label="Loading models…"><ListBones rows={12} /></SkeletonRegion> : error || !data ? <ErrorBanner error={error ?? 'No data'} onRetry={reload} /> : (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            {data.models.map((m) => <Card key={m.key}><ModelBlock model={m} /></Card>)}
          </div>
        )}
      </section>

      <section className="mt-16" aria-labelledby="data">
        <h2 id="data" className="font-serif text-3xl font-medium text-ink">Training data and limits</h2>
        <div className="mt-6 grid grid-cols-1 gap-5 lg:grid-cols-2">
          {DATASETS.map((d) => <Card key={d.name} title={d.name} subtitle={d.role}><KeyValue rows={d.rows} /></Card>)}
        </div>
        <ul className="mt-6 grid gap-x-10 gap-y-4 text-sm leading-relaxed text-soft lg:grid-cols-3">
          {LIMITS.map((l) => <li key={l} className="border-t border-rule-strong pt-3">{l}</li>)}
        </ul>
      </section>

      <section className="mt-16" aria-labelledby="literature">
        <h2 id="literature" className="font-serif text-3xl font-medium text-ink">Literature</h2>
        <p className="mb-6 mt-2 text-sm text-soft">{references.length} peer-reviewed sources, oldest first. Bibliographic data verified against Crossref; the DOI links need internet.</p>
        <ul>
          {byYear.map((ref) => (
            <li key={ref.id} className="grid gap-x-8 gap-y-2 border-t border-rule-strong py-6 md:grid-cols-[5rem_minmax(0,1fr)]">
              <p className="tabular font-serif text-2xl text-muted">{ref.year}</p>
              <div className="min-w-0">
                <h3 className="max-w-3xl font-serif text-xl font-medium leading-snug text-ink">{ref.title}</h3>
                <p className="mt-1.5 text-sm text-muted">{ref.authors}. {ref.venue}.</p>
                <p className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1.5">
                  <Tag>{ref.topic}</Tag>
                  <a href={`https://doi.org/${ref.doi}`} target="_blank" rel="noreferrer noopener" className="inline-flex min-w-0 items-center gap-1 break-all text-xs text-forest underline decoration-rule-strong underline-offset-4 hover:decoration-forest">
                    doi:{ref.doi} <ExternalLink className="h-3 w-3 shrink-0" aria-hidden />
                  </a>
                </p>
                <dl className="mt-4 grid gap-x-8 gap-y-3 text-sm leading-relaxed text-soft lg:grid-cols-2">
                  {([['Approach', ref.approach, 'text-ink'], ['Relevance here', ref.relevance, 'text-ink'], ['Strength', ref.strength, 'text-ok'], ['Limitation', ref.limitation, 'text-warn']] as const).map(([k, v, tone]) => (
                    <div key={k}><dt className={`text-xs font-semibold ${tone}`}>{k}</dt><dd>{v}</dd></div>
                  ))}
                </dl>
              </div>
            </li>
          ))}
        </ul>
      </section>
    </>
  )
}

/** Each stage waits for its own turn on screen: on a phone they are read one below the other. */
function Stage({ step, detail, glyph, index }: { step: string; detail: string; glyph: ReactNode; index: number }) {
  return (
    <li ref={useReveal<HTMLLIElement>()} className="stage pt-4" style={{ '--i': index } as CSSProperties}>
      <svg viewBox="0 0 100 64" className="h-20 w-auto" aria-hidden>{glyph}</svg>
      <h3 className="mt-4 flex gap-2.5 font-serif text-lg font-semibold leading-snug text-ink"><span className="tabular font-normal text-muted">{index + 1}</span>{step}</h3>
      <p className="mt-1.5 text-sm leading-relaxed text-soft">{detail}</p>
    </li>
  )
}

function ModelBlock({ model }: { model: ModelInfo }) {
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="mr-1 font-serif text-lg font-semibold leading-snug text-ink">{model.display_name}</h3>
        <Tag>{DOMAIN_SHORT[model.domain] ?? model.domain}</Tag>
        <Tag tone={model.family === 'transformer' ? 'accent' : 'default'}>{model.family}</Tag>
        <span className={`text-xs ${model.available ? 'text-ok' : 'text-bad'}`}>{model.available ? 'trained checkpoint loaded on demand' : 'no trained checkpoint'}</span>
      </div>
      <p className="mt-2 text-sm leading-relaxed text-soft">{model.architecture}</p>
      <p className="mt-1.5 text-xs leading-relaxed text-muted">Reference: {model.reference}</p>
      <div className="mt-4 border-t border-rule pt-4">
        <KeyValue rows={[
          ['Parameters', params(model.parameters)],
          ['Checkpoint', model.checkpoint ? <span key="c" className="font-mono text-xs">{model.checkpoint.version}</span> : 'n/a'],
          ['Best epoch / val F1', model.checkpoint ? `${model.checkpoint.epoch} / ${pct(model.checkpoint.val_f1)}` : 'n/a'],
          ['Saved', dateTime(model.checkpoint?.saved_utc)],
          ['Test F1 / IoU', model.benchmark ? `${pct(model.benchmark.f1)} / ${pct(model.benchmark.iou)}` : 'not benchmarked'],
        ]} />
      </div>
      {!model.available && model.unavailable_reason && <p className="mt-2 text-xs text-bad">{model.unavailable_reason}</p>}
    </div>
  )
}
