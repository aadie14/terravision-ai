import { BarChart3, Download, FlaskConical } from 'lucide-react'
import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, LabelList, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

import { CityChart } from '../components/CityChart'
import { Reveal } from '../components/motion'
import { SectionHead } from '../components/Section'
import { BenchmarkSkeleton } from '../components/Skeleton'
import { useToast } from '../components/Toasts'
import { Button, Card, cx, EmptyState, ErrorBanner, Meter, PageHeader, Tag } from '../components/ui'
import { api } from '../lib/api'
import { dateTime, MODEL_COLORS, num, params, pct } from '../lib/format'
import { prefersReducedMotion } from '../lib/fresh'
import { toApiError, useAsync } from '../lib/hooks'
import type { BenchmarkModel, CrossDomainResult, SampleRun } from '../lib/types'

const METRICS = ['precision', 'recall', 'f1', 'iou', 'accuracy'] as const
const LABELS: Record<(typeof METRICS)[number], string> = { precision: 'Precision', recall: 'Recall', f1: 'F1', iou: 'IoU', accuracy: 'Accuracy' }

const HEADER = (
  <PageHeader
    eyebrow="Evaluation"
    title="Model comparison"
    description="Transformer versus CNN on identical held-out data. Every number is read from a stored evaluation run; nothing is hard-coded."
  />
)

export function ComparePage() {
  const { notify } = useToast()
  const { data, error, loading, reload } = useAsync(() => api.evaluationSummary(), [])
  const [running, setRunning] = useState(false)
  const [latest, setLatest] = useState<SampleRun | null>(null)

  if (loading && !data) return <>{HEADER}<BenchmarkSkeleton /></>
  if (error || !data) return <ErrorBanner error={error ?? 'No data'} onRetry={reload} title="Evaluation results unavailable" />

  const bench = data.benchmark_available ? data.benchmark : null
  const sampleRun = latest ?? data.sample_runs[0] ?? null

  const runSamples = async () => {
    setRunning(true)
    try {
      setLatest(await api.runEvaluation())
      notify('success', 'In-app evaluation finished.')
    } catch (err) {
      notify('error', toApiError(err).message)
    } finally {
      setRunning(false)
    }
  }

  return (
    <>
      {HEADER}

      {bench ? (
        <>
        <nav aria-label="On this page" className="-mt-2 mb-10 flex flex-wrap items-center gap-x-6 gap-y-2 text-sm">
          {[...Object.keys(bench.datasets).map((name) => [name, name]), ...(bench.cross_domain.length ? [['shift', 'Cross-domain']] : []), ['live', 'Live check']].map(([key, label]) => (
            <button key={key} type="button" className="text-forest underline decoration-rule-strong underline-offset-4 hover:decoration-forest"
              onClick={() => document.getElementById(`bench-${key}`)?.scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', block: 'start' })}>
              {label}
            </button>
          ))}
          {data.figures.metrics_csv && (
            <a href={data.figures.metrics_csv} download className="flex items-center gap-1.5 text-soft underline decoration-rule-strong underline-offset-4 hover:decoration-forest sm:ml-auto">
              <Download className="h-3.5 w-3.5" aria-hidden /> All metrics (CSV)
            </a>
          )}
        </nav>
        <div className="space-y-14">
          {Object.entries(bench.datasets).map(([name, ds], i) => (
            <section key={name} id={`bench-${name}`} className="scroll-mt-6" aria-label={`${name} benchmark`}>
              <SectionHead number={i + 1} title={DATASET_TITLES[name] ?? name} />
              <BenchmarkSection dataset={name} evaluation={ds.evaluation} models={ds.models} generated={bench.generated_utc} figures={data.figures} />
            </section>
          ))}
          {bench.cross_domain.length > 0 && <CrossDomainCard rows={bench.cross_domain} oscd={bench.datasets.OSCD?.models ?? []} />}
        </div>
        </>
      ) : (
        <EmptyState icon={<BarChart3 className="h-8 w-8" />} title="No benchmark has been run yet">
          Train the models, then run <code className="font-mono text-soft">python -m ml.evaluate --cross-domain</code> to evaluate them on the
          held-out LEVIR-CD and OSCD test data. Results will appear here automatically.
        </EmptyState>
      )}

      <div id="bench-live" className="scroll-mt-6 pt-10">
      <Card title="In-app check on bundled samples"
        subtitle="Runs every available model over the labelled sample pairs of its own imagery domain (a quick live demonstration, not the benchmark)"
        action={<Button variant="primary" loading={running} onClick={runSamples}><FlaskConical className="h-4 w-4" aria-hidden /> Run now</Button>}>
        {sampleRun ? <SampleRunTable run={sampleRun} /> : (
          <p className="text-sm text-muted">No in-app evaluation has been run yet. Press “Run now” to evaluate the models live.</p>
        )}
      </Card>
      </div>
    </>
  )
}

const DATASET_TITLES: Record<string, string> = {
  'LEVIR-CD': 'LEVIR-CD — 0.5 m very-high-resolution building change',
  OSCD: 'OSCD — real Sentinel-2 (10 m) urban change',
}

function CrossDomainCard({ rows, oscd }: { rows: CrossDomainResult[]; oscd: BenchmarkModel[] }) {
  // the same network before and after it was fine-tuned on Sentinel-2 imagery
  const pairs = rows.flatMap((before) => {
    const after = oscd.find((m) => m.family === (before.model.includes('swin') ? 'transformer' : 'cnn'))
    return after && before.f1 !== null && after.f1 !== null ? [{ before: before.f1, after: after.f1, name: before.display_name, color: MODEL_COLORS[after.model] }] : []
  })
  return (
    <section id="bench-shift" className="scroll-mt-6">
    <Card title="Domain shift: does a LEVIR-CD model work on Sentinel-2?"
      subtitle="Same OSCD test cities, models trained only on 0.5 m LEVIR-CD imagery versus models fine-tuned on OSCD">
      {pairs.length > 0 && (
        <Reveal className="mb-6"><dl className="grid gap-x-10 gap-y-6 md:grid-cols-2">
          {pairs.map((p) => (
            <div key={p.name}>
              <dt className="text-sm text-soft">{p.name}, F1 after fine-tuning</dt>
              <dd>
                <span className="tabular mt-1 block font-serif text-3xl text-ink"><span className="text-muted">{pct(p.before, 1)}</span> → {pct(p.after, 1)}</span>
                <Meter value={p.after} color={p.color} />
              </dd>
            </div>
          ))}
        </dl></Reveal>
      )}
      <div className="overflow-x-auto">
        <table className="tabular w-full min-w-[620px] text-left text-sm">
          <thead className="eyebrow">
            <tr className="border-b border-rule">
              <th className="px-3 py-2 font-medium">Model</th><th className="px-3 py-2 font-medium">Trained on</th>
              <th className="px-3 py-2 text-right font-medium">Precision</th><th className="px-3 py-2 text-right font-medium">Recall</th>
              <th className="px-3 py-2 text-right font-medium">F1</th><th className="px-3 py-2 text-right font-medium">IoU</th>
            </tr>
          </thead>
          <tbody>
            {[...rows.map((r) => ({ ...r, trained: 'LEVIR-CD only' })), ...oscd.map((m) => ({ ...m, trained: 'LEVIR-CD → OSCD fine-tune' }))].map((r) => (
              <tr key={`${r.model}-${r.trained}`} className="border-b border-rule last:border-0">
                <td className="px-3 py-2.5 font-medium text-ink">{r.display_name}</td>
                <td className="px-3 py-2.5 text-soft">{r.trained}</td>
                <td className="px-3 py-2.5 text-right">{pct(r.precision)}</td>
                <td className="px-3 py-2.5 text-right">{pct(r.recall)}</td>
                <td className="px-3 py-2.5 text-right">{pct(r.f1)}</td>
                <td className="px-3 py-2.5 text-right">{pct(r.iou)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-xs text-subtle">
        This is why a LEVIR-CD model reports almost no change on Sentinel-2 imagery: at 10 m a building is one or two pixels. The Sentinel-2 models
        are the ones the satellite map uses.
      </p>
    </Card>
    </section>
  )
}

function BenchmarkSection({ dataset, evaluation, models, generated, figures }: { dataset: string; evaluation: string | null; models: BenchmarkModel[]; generated: string; figures: Record<string, string> }) {
  const chart = METRICS.map((metric) => ({
    metric: LABELS[metric],
    ...Object.fromEntries(models.map((m) => [m.model, m[metric] != null ? Number(((m[metric] as number) * 100).toFixed(2)) : 0])),
  }))
  const best = (metric: (typeof METRICS)[number]) =>
    models.reduce<BenchmarkModel | null>((top, m) => (m[metric] != null && (top === null || (m[metric] as number) > (top[metric] as number)) ? m : top), null)?.model

  const thresholds = [...new Set(models.map((m) => m.threshold))]
  const ranked = [...models].sort((a, b) => (b.f1 ?? 0) - (a.f1 ?? 0))
  const lead = ranked.length > 1 && ranked[0].f1 != null && ranked[1].f1 != null ? (ranked[0].f1 - ranked[1].f1) * 100 : null

  return (
    <>
      {lead !== null && (
        <p className="mb-6 max-w-3xl text-[1.0625rem] leading-relaxed text-soft">
          {ranked[0].display_name} leads by {lead.toFixed(1)} points of F1, with {(ranked[0].parameters / ranked[1].parameters).toFixed(0)}× the parameters
          and {(ranked[0].latency_ms_median / ranked[1].latency_ms_median).toFixed(1)}× the time per tile.
        </p>
      )}
      <Card title={`${dataset} test split`} subtitle={`${models[0]?.num_images ? `${num(models[0].num_images)} held-out test cities` : `${num(models[0]?.num_patches)} held-out patches`} · ${evaluation ?? ''} · ${thresholds.length === 1 ? `threshold ${thresholds[0]}` : 'each model at its validation-selected threshold'} · evaluated ${dateTime(generated)}`}>
        <Reveal className="grid grid-cols-1 items-center gap-8 xl:grid-cols-[17rem_minmax(0,1fr)]">
        <dl className="grid gap-6 sm:grid-cols-2 xl:grid-cols-1">
          {ranked.map((m) => (
            <div key={m.model}>
              <dt className="flex items-center gap-2 text-sm text-soft"><span className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: MODEL_COLORS[m.model] ?? '#5f6961' }} aria-hidden />{m.display_name}</dt>
              <dd>
                <span className="tabular mt-1 block font-serif text-4xl text-ink">{pct(m.f1, 1)} <span className="font-sans text-sm text-muted">F1</span></span>
                <Meter value={m.f1 ?? 0} color={MODEL_COLORS[m.model]} />
                <span className="tabular mt-2 block text-xs text-muted">IoU {pct(m.iou, 1)} · {params(m.parameters)} params · threshold {m.threshold}</span>
              </dd>
            </div>
          ))}
        </dl>
        <div className="h-72 min-w-0">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chart} margin={{ top: 22, right: 8, left: -12, bottom: 0 }} barGap={6}>
              <CartesianGrid stroke="#d8dacf" strokeDasharray="2 4" vertical={false} />
              <XAxis dataKey="metric" stroke="#525c54" fontSize={11} tickLine={false} interval={0} />
              <YAxis domain={[0, 100]} stroke="#525c54" fontSize={12} tickLine={false} axisLine={false} unit="%" />
              <Tooltip cursor={{ fill: 'rgb(229 232 222 / 0.6)' }} contentStyle={{ background: '#fbfaf6', border: '1px solid #b9bfb1', borderRadius: 4, color: '#242a26', fontSize: 12 }}
                formatter={(value) => `${Number(value).toFixed(2)}%`} />
              <Legend itemSorter={null} wrapperStyle={{ fontSize: 12 }} formatter={(label) => <span className="text-soft">{label}</span>} />
              {ranked.map((m) => (
                <Bar key={m.model} dataKey={m.model} name={m.display_name} fill={MODEL_COLORS[m.model] ?? '#5f6961'} radius={[2, 2, 0, 0]} maxBarSize={44}
                  isAnimationActive={false}>
                  <LabelList dataKey={m.model} position="top" fontSize={11} fill="#3e4740" className="bar-value" formatter={(value) => Number(value).toFixed(1)} />
                </Bar>
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
        </Reveal>
        <p className="mt-4 text-xs text-muted">Most pixels never change, so accuracy is high for every model. F1 and IoU say more about change detection.</p>
      </Card>

      {models.some((m) => m.per_city?.length) && (
        <Card className="mt-5" title="Results differ from city to city" subtitle="F1 for each held-out test city. “Really changed” is the labelled share of changed pixels">
          <CityChart models={models} />
        </Card>
      )}

      <Card className="mt-5" title="Benchmark table">
        <div className="overflow-x-auto">
          <table className="tabular w-full min-w-[760px] text-left text-sm">
            <thead className="eyebrow">
              <tr className="border-b border-rule">
                <th className="px-3 py-2 font-medium">Model</th>
                {METRICS.map((m) => <th key={m} className="px-3 py-2 text-right font-medium">{LABELS[m]}</th>)}
                <th className="px-3 py-2 text-right font-medium">Params</th>
                <th className="px-3 py-2 text-right font-medium">Latency</th>
                <th className="px-3 py-2 text-right font-medium">Peak VRAM</th>
              </tr>
            </thead>
            <tbody>
              {ranked.map((m) => (
                <tr key={m.model} className="border-b border-rule last:border-0">
                  <td className="px-3 py-3">
                    <div className="flex items-center gap-2 font-medium text-ink">
                      <span className="h-2.5 w-2.5 shrink-0 rounded-sm" style={{ background: MODEL_COLORS[m.model] ?? '#5f6961' }} aria-hidden /> {m.display_name}
                    </div>
                    <div className="mt-0.5 font-mono text-[11px] text-subtle">{m.checkpoint}</div>
                  </td>
                  {METRICS.map((metric) => (
                    <td key={metric} className={`px-3 py-3 text-right ${best(metric) === m.model ? 'font-semibold text-forest' : 'text-soft'}`}>{pct(m[metric])}</td>
                  ))}
                  <td className="px-3 py-3 text-right text-soft">{params(m.parameters)}</td>
                  <td className="px-3 py-3 text-right text-soft">{m.latency_ms_median.toFixed(1)} ms</td>
                  <td className="px-3 py-3 text-right text-soft">{m.peak_gpu_mb != null ? `${num(m.peak_gpu_mb)} MB` : 'n/a'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-subtle">
          Metrics are for the change class over all test pixels. Latency is the median forward pass for one 256×256 bitemporal tile (batch 1) on{' '}
          {models[0]?.gpu_name ?? models[0]?.device}. Best value per column is highlighted.
        </p>
      </Card>

      <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-2">
        {ranked.map((m) => {
          const [[tn, fp], [fn, tp]] = m.confusion_matrix.matrix
          return (
            <Card key={m.model} title={`Confusion matrix — ${m.display_name}`} subtitle="Pixels, rows = ground truth. Percentages are shares of each row">
              <table className="tabular w-full border-separate border-spacing-1 text-center text-sm">
                <thead><tr><th /><th className="text-xs font-medium text-muted">Pred: no change</th><th className="text-xs font-medium text-muted">Pred: change</th></tr></thead>
                <tbody>
                  <tr><th className="pr-2 text-right text-xs font-medium text-muted">True: no change</th>
                    <Cell className="bg-sage" value={tn} of={tn + fp} /><Cell className="bg-bad/15" value={fp} of={tn + fp} /></tr>
                  <tr><th className="pr-2 text-right text-xs font-medium text-muted">True: change</th>
                    <Cell className="bg-info/15" value={fn} of={fn + tp} /><Cell className="bg-ok/15" value={tp} of={fn + tp} /></tr>
                </tbody>
              </table>
              {figures[`${m.model}_examples`] && (
                <details className="mt-4">
                  <summary className="cursor-pointer text-sm text-forest">Show test-split prediction examples</summary>
                  <img src={figures[`${m.model}_examples`]} alt={`${m.display_name} prediction examples`} loading="lazy" className="mt-3 w-full rounded-lg border border-rule" />
                </details>
              )}
            </Card>
          )
        })}
      </div>
    </>
  )
}

function Cell({ value, of, className }: { value: number; of: number; className: string }) {
  return (
    <td className={cx('rounded px-2 py-3', className)}>
      <span className="block text-ink">{num(value)}</span>
      <span className="block text-xs text-soft">{of ? pct(value / of, 1) : 'n/a'}</span>
    </td>
  )
}

function SampleRunTable({ run }: { run: SampleRun }) {
  return (
    <>
      <div className="mb-3 flex flex-wrap items-center gap-2 text-xs text-muted">
        <Tag>sample data</Tag>
        <span>{run.samples.length} labelled pairs · {run.threshold ? `threshold ${run.threshold}` : 'each model at its validation-selected threshold'} · {dateTime(run.created_at)}</span>
      </div>
      <div className="overflow-x-auto">
        <table className="tabular w-full min-w-[560px] text-left text-sm">
          <thead className="eyebrow">
            <tr className="border-b border-rule">
              <th className="px-3 py-2 font-medium">Model</th>
              <th className="px-3 py-2 text-right font-medium">Precision</th>
              <th className="px-3 py-2 text-right font-medium">Recall</th>
              <th className="px-3 py-2 text-right font-medium">F1</th>
              <th className="px-3 py-2 text-right font-medium">IoU</th>
              <th className="px-3 py-2 text-right font-medium">Mean time / pair</th>
            </tr>
          </thead>
          <tbody>
            {run.models.map((m) => (
              <tr key={m.model} className="border-b border-rule last:border-0">
                <td className="px-3 py-2.5 font-medium text-ink">
                  {m.display_name}
                  {m.dataset && <div className="text-xs font-normal text-subtle">{m.dataset} samples · {m.samples?.length ?? 0} pairs{m.threshold != null ? ` · threshold ${m.threshold}` : ''}</div>}
                </td>
                <td className="px-3 py-2.5 text-right">{pct(m.precision)}</td>
                <td className="px-3 py-2.5 text-right">{pct(m.recall)}</td>
                <td className="px-3 py-2.5 text-right">{pct(m.f1)}</td>
                <td className="px-3 py-2.5 text-right">{pct(m.iou)}</td>
                <td className="px-3 py-2.5 text-right">{(m.mean_inference_seconds * 1000).toFixed(0)} ms ({m.device})</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-xs text-subtle">{run.scope}. Counts are pooled over all pixels of the listed pairs.</p>
    </>
  )
}
