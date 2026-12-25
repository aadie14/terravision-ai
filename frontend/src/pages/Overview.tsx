import { Activity, ArrowRight, Boxes, Cpu, Layers, MapPin, Maximize, Percent, PlusCircle } from 'lucide-react'
import { Link } from 'react-router-dom'

import { AnalysisTable } from '../components/AnalysisTable'
import { Disclosure } from '../components/Disclosure'
import { IndiaMap } from '../components/IndiaMap'
import { Button, Card, EmptyState, ErrorBanner, Spinner, StatCard } from '../components/ui'
import { api, artifactUrl } from '../lib/api'
import { dateTime, num, pct } from '../lib/format'
import type { AnalysisSummary } from '../lib/types'
import { useAsync } from '../lib/hooks'

export function OverviewPage() {
  const { data, error, loading, reload } = useAsync(
    () => Promise.all([api.stats(), api.models(), api.system(), api.listAnalyses({ limit: 8 })]),
    [],
    8000,
  )

  const geo = useAsync(() => api.boundaries().catch(() => null), [])

  if (loading && !data) return <Spinner label="Loading dashboard…" />
  if (error && !data) return <ErrorBanner error={error} onRetry={reload} title="Dashboard unavailable" />
  if (!data) return null
  const [stats, models, system, recent] = data
  const available = models.models.filter((m) => m.available)
  const gpu = system.compute.device === 'cuda'

  return (
    <>
      <section className="surface relative mb-5 overflow-hidden px-6 py-8 sm:px-10">
        <div className="relative z-10 max-w-2xl">
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-accent-300">Geospatial intelligence · India</p>
          <h1 className="mt-3 text-4xl font-semibold leading-tight tracking-tight text-ink-100">See what changed on the ground, district by district.</h1>
          <p className="mt-3 text-ink-300">Compare two Sentinel-2 or uploaded images of the same place. TerraVision marks predicted change, measures it and names the location from the image coordinates.</p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Link to="/new"><Button variant="primary" className="px-5 py-2.5"><PlusCircle className="h-4 w-4" aria-hidden /> New analysis</Button></Link>
            <Link to="/history"><Button className="px-5 py-2.5">Open history <ArrowRight className="h-4 w-4" aria-hidden /></Button></Link>
          </div>
        </div>
      </section>
      {error && <div className="mb-4"><ErrorBanner error={error} onRetry={reload} title="Live refresh failed — showing last known data" /></div>}

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatCard label="Total analyses" value={num(stats.total)} icon={<Layers className="h-4 w-4" />}
          hint={`${num(stats.completed)} completed${stats.in_progress ? ` · ${stats.in_progress} in progress` : ''}`} />
        <StatCard label="Total changed area" tone="accent" icon={<Maximize className="h-4 w-4" />}
          value={stats.analyses_with_area ? `${((stats.total_changed_area_m2 ?? 0) / 1e6).toFixed(2)} km²` : 'n/a'}
          hint={stats.analyses_with_area ? `predicted, summed over ${stats.analyses_with_area} georeferenced run${stats.analyses_with_area === 1 ? "" : "s"} (repeats count again)` : 'no georeferenced analysis yet'} />
        <StatCard label="Mean changed share" icon={<Percent className="h-4 w-4" />}
          value={stats.mean_changed_percent != null ? `${stats.mean_changed_percent.toFixed(2)}%` : 'n/a'}
          hint={stats.last_changed_percent != null ? `mean share per run · latest ${stats.last_changed_percent.toFixed(2)}%` : 'no completed analyses yet'} />
        <StatCard label="Geographic coverage" icon={<MapPin className="h-4 w-4" />} value={`${stats.districts_covered?.length ?? 0} ${stats.districts_covered?.length === 1 ? "district" : "districts"}`}
          hint={stats.states_covered?.length ? stats.states_covered.join(', ') : '36 states and UTs supported'} />
      </div>

      <div className="mt-5 grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <Card title="Indian geographic coverage" subtitle={stats.states_covered?.length ? 'Highlighted: states with a completed analysis' : 'States light up once analysed'}>
          {geo.data?.features ? <IndiaMap shapes={geo.data} highlighted={stats.states_covered ?? []} /> : <p className="py-16 text-center text-sm text-ink-500">Boundary map unavailable.</p>}
        </Card>
        <LatestAnalysis item={recent.items.find((a) => a.status === 'completed')} />
      </div>

      <Card className="mt-5" title="Recent analyses"
        action={<Link to="/history" className="text-xs text-accent-300 hover:underline">View all</Link>}>
        {recent.items.length === 0 ? (
          <EmptyState icon={<Activity className="h-8 w-8" />} title="No analyses yet"
            action={<Link to="/new"><Button variant="primary">Run your first analysis</Button></Link>}>
            Fetch Sentinel-2 scenes, upload two co-registered images or open a bundled sample.
          </EmptyState>
        ) : (
          <AnalysisTable items={recent.items} />
        )}
      </Card>

      <Disclosure title={`System and model status · ${available.length} of ${models.models.length} models ready${stats.failed ? ` · ${stats.failed} failed analyses` : ''}`} className="mt-4">
      <div className="grid gap-4 lg:grid-cols-4">
        <StatCard label="Failed" value={num(stats.failed)} tone={stats.failed ? 'bad' : 'default'} hint="analyses that did not finish" />
        <Card title="Models" subtitle={`${available.length} of ${models.models.length} available`}
          action={<Link to="/compare" className="text-xs text-accent-300 hover:underline">Compare</Link>}>
          <ul className="space-y-3">
            {models.models.map((m) => (
              <li key={m.key} className="flex items-start gap-3">
                <Boxes className={`mt-0.5 h-4 w-4 shrink-0 ${m.available ? 'text-accent-400' : 'text-ink-500'}`} aria-hidden />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-2 text-sm">
                    <span className="truncate font-medium text-ink-100">{m.display_name}</span>
                    <span className={m.available ? 'text-xs text-ok' : 'text-xs text-bad'}>{m.available ? 'ready' : 'unavailable'}</span>
                  </div>
                  <p className="mt-0.5 text-xs text-ink-400">
                    {m.benchmark?.f1 != null
                      ? `${m.benchmark.dataset ?? 'Test'} test F1 ${pct(m.benchmark.f1, 2)} · IoU ${pct(m.benchmark.iou, 2)}`
                      : m.available ? 'Not benchmarked yet' : (m.unavailable_reason ?? 'No checkpoint')}
                  </p>
                </div>
              </li>
            ))}
          </ul>
        </Card>

        <Card title="Compute" subtitle="Inference device used by the API">
          <div className="flex items-center gap-3">
            <div className={`flex h-10 w-10 items-center justify-center rounded-lg ${gpu ? 'bg-accent-500/15 text-accent-300' : 'bg-warn/15 text-warn'}`}>
              <Cpu className="h-5 w-5" aria-hidden />
            </div>
            <div className="min-w-0">
              <div className="truncate text-sm font-semibold text-ink-100">{gpu ? system.compute.gpu_name : 'CPU (no CUDA device)'}</div>
              <div className="text-xs text-ink-400">
                {gpu ? `CUDA ${system.compute.cuda_version} · mixed precision ${system.compute.amp ? 'on' : 'off'}` : 'GPU acceleration unavailable — inference is slower'}
              </div>
            </div>
          </div>
          {gpu && system.compute.gpu_memory_total_mb != null && system.compute.gpu_memory_free_mb != null && (
            <div className="mt-4">
              <div className="mb-1 flex justify-between text-xs text-ink-400">
                <span>GPU memory in use</span>
                <span className="tabular">
                  {num(system.compute.gpu_memory_total_mb - system.compute.gpu_memory_free_mb)} / {num(system.compute.gpu_memory_total_mb)} MB
                </span>
              </div>
              <div className="h-2 overflow-hidden rounded-full bg-ink-700">
                <div className="h-full rounded-full bg-accent-400"
                  style={{ width: `${Math.min(100, ((system.compute.gpu_memory_total_mb - system.compute.gpu_memory_free_mb) / system.compute.gpu_memory_total_mb) * 100)}%` }} />
              </div>
            </div>
          )}
          <p className="mt-4 text-xs text-ink-500">PyTorch {system.compute.torch} · Python {system.platform.python} · {system.platform.os}</p>
        </Card>

        <Card title="Runs per model" subtitle="All analyses stored in the database">
          {Object.keys(stats.by_model).length === 0 ? (
            <p className="text-sm text-ink-400">No analyses have been run yet.</p>
          ) : (
            <ul className="space-y-3">
              {models.models.map((m) => {
                const count = stats.by_model[m.key] ?? 0
                return (
                  <li key={m.key}>
                    <div className="mb-1 flex justify-between text-xs text-ink-300">
                      <span>{m.display_name}</span>
                      <span className="tabular">{count}</span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-ink-700">
                      <div className={`h-full rounded-full ${m.family === 'transformer' ? 'bg-accent-400' : 'bg-amber-500'}`}
                        style={{ width: `${stats.total ? (count / stats.total) * 100 : 0}%` }} />
                    </div>
                  </li>
                )
              })}
            </ul>
          )}
        </Card>
      </div>
      </Disclosure>
    </>
  )
}

function LatestAnalysis({ item }: { item?: AnalysisSummary }) {
  const full = useAsync(() => (item ? api.getResults(item.id).catch(() => null) : Promise.resolve(null)), [item?.id])
  if (!item) {
    return (
      <Card title="Latest analysis">
        <p className="py-16 text-center text-sm text-ink-500">Nothing completed yet.</p>
      </Card>
    )
  }
  const found = full.data?.results?.location
  const geospatial = full.data?.results?.geospatial
  return (
    <Card title="Latest analysis" subtitle={dateTime(item.created_at)}
      action={<Link to={`/results/${item.id}`} className="text-xs text-accent-300 hover:underline">Open</Link>}>
      <div className="relative overflow-hidden rounded-2xl border border-ink-700">
        <img src={artifactUrl(item.id, 'overlay')} alt="Latest change overlay" className="aspect-[16/9] w-full object-cover" />
      </div>
      <p className="mt-4 truncate text-sm font-semibold text-ink-100">{found?.primary_district ? `${found.primary_district}, ${found.primary_state}` : 'Location not available from imagery'}</p>
      <p className="tabular mt-1 text-sm text-ink-400">
        {pct(item.changed_fraction)} of pixels changed{geospatial ? ` · ${(geospatial.changed_area_m2 / 1e4).toFixed(2)} ha` : ''}
      </p>
    </Card>
  )
}
