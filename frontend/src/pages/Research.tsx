import { ExternalLink } from 'lucide-react'

import { Architecture } from '../components/Architecture'
import { PixelScale } from '../components/Illustrations'
import { SectionHead } from '../components/Section'
import { Card, ErrorBanner, KeyValue, PageHeader, Tag } from '../components/ui'
import { ListBones, SkeletonRegion } from '../components/Skeleton'
import references from '../data/references.json'
import { api } from '../lib/api'
import { dateTime, DOMAIN_SHORT, params, pct } from '../lib/format'
import { useAsync } from '../lib/hooks'
import type { ModelInfo } from '../lib/types'

const DATASETS: { name: string; role: string; metres: 0.5 | 10; rows: [string, string][] }[] = [
  { name: 'LEVIR-CD', role: 'Trains the 0.5 m models', metres: 0.5, rows: [
    ['Reference', 'Chen & Shi, 2020'],
    ['Imagery', '637 pairs · 1024×1024 px · 0.5 m/pixel'],
    ['Place', 'Texas, USA'],
    ['Split', '445 train / 64 val / 128 test'],
    ['Labels', 'Building change, drawn by hand'],
    ['Changed test pixels', '5.09%'],
    ['Licence', 'Academic use only'],
  ] },
  { name: 'OSCD', role: 'Fine-tunes the Sentinel-2 models', metres: 10, rows: [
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
        eyebrow="Technical report"
        title="Research & model information"
        description="Vision Transformers for Satellite Land-Use Monitoring — how the models work, what they were trained on, and the literature the design builds on."
      />

      <section aria-labelledby="architecture">
        <SectionHead id="architecture" number={1} title="From two images to one change mask">The primary model is a Siamese Swin Transformer: both dates pass through the same network with the same weights, so their features can be compared directly.</SectionHead>
        <Architecture />
      </section>

      <section className="mt-16" aria-labelledby="models">
        <SectionHead id="models" number={2} title="Registered models">Read live from the backend. Each CNN is the baseline for the transformer trained on the same imagery.</SectionHead>
        {loading && !data ? <SkeletonRegion label="Loading models…"><ListBones rows={12} /></SkeletonRegion> : error || !data ? <ErrorBanner error={error ?? 'No data'} onRetry={reload} /> : (
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            {data.models.map((m) => <Card key={m.key}><ModelBlock model={m} /></Card>)}
          </div>
        )}
      </section>

      <section className="mt-16" aria-labelledby="data">
        <SectionHead id="data" number={3} title="Training data and limits">The two datasets see the ground twenty times apart in detail, which is why each has its own pair of models.</SectionHead>
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          {DATASETS.map((d) => <Card key={d.name} title={d.name} subtitle={d.role}><div className="mb-5 border-b border-rule pb-5"><PixelScale metres={d.metres} /></div><KeyValue rows={d.rows} /></Card>)}
        </div>
        <ul className="mt-6 grid gap-x-10 gap-y-4 text-sm leading-relaxed text-soft lg:grid-cols-3">
          {LIMITS.map((l) => <li key={l} className="border-t border-rule-strong pt-3">{l}</li>)}
        </ul>
      </section>

      <section className="mt-16" aria-labelledby="literature">
        <SectionHead id="literature" number={4} title="Literature">{references.length} peer-reviewed sources, oldest first. Bibliographic data verified against Crossref; the DOI links need internet.</SectionHead>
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
