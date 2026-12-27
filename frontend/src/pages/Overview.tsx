import { Activity, ArrowRight, Boxes, Cpu, Layers, MapPin, Maximize, Percent, PlusCircle } from 'lucide-react'
import { Link } from 'react-router-dom'

import { AnalysisTable } from '../components/AnalysisTable'
import { Disclosure } from '../components/Disclosure'
import { IndiaMap } from '../components/IndiaMap'
import { Bone, DashboardSkeleton } from '../components/Skeleton'
import { Button, Card, EmptyState, ErrorBanner, StatCard } from '../components/ui'
import { useTintedOverlay } from '../components/maskOverlay'
import { api, artifactUrl } from '../lib/api'
import { dateTime, MODEL_COLORS, num, pct } from '../lib/format'
import type { AnalysisSummary } from '../lib/types'
import { useAsync } from '../lib/hooks'

/** Set straight on the page, so the contour lines behind it stay visible. */
function Hero() {
  return (
    <section className="mb-12 max-w-3xl pt-4 sm:pt-8">
      <p className="eyebrow">Geospatial intelligence · India</p>
      <h1 className="mt-4 text-balance font-serif text-4xl font-medium leading-[1.08] tracking-tight text-ink sm:text-6xl">See what changed on the ground, district by district.</h1>
      <p className="mt-5 max-w-2xl text-[1.0625rem] leading-relaxed text-soft">Compare two Sentinel-2 or uploaded images of the same place. TerraVision marks predicted change, measures it and names the location from the image coordinates.</p>
      <div className="mt-8 flex flex-wrap gap-3">
        <Link to="/new"><Button variant="primary" className="px-5 py-2.5"><PlusCircle className="h-4 w-4" aria-hidden /> New analysis</Button></Link>
        <Link to="/history"><Button className="px-5 py-2.5">Open history <ArrowRight className="h-4 w-4 transition-transform duration-200 group-hover/btn:translate-x-0.5" aria-hidden /></Button></Link>
      </div>
    </section>
  )
}

export function OverviewPage() {
  const { data, error, loading, reload } = useAsync(
    () => Promise.all([api.stats(), api.models(), api.system(), api.listAnalyses({ limit: 8 })]),
    [],
    8000,
  )

  const geo = useAsync(() => api.boundaries().catch(() => null), [])

  if (loading && !data) return <><Hero /><DashboardSkeleton /></>
  if (error && !data) return <ErrorBanner error={error} onRetry={reload} title="Dashboard unavailable" />
  if (!data) return null
  const [stats, models, system, recent] = data
  const available = models.models.filter((m) => m.available)
  const gpu = system.compute.device === 'cuda'

  return (
    <>
      <Hero />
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
          {geo.data?.features ? <IndiaMap shapes={geo.data} highlighted={stats.states_covered ?? []} />
            : geo.loading ? <Bone className="h-[26rem] w-full" /> : <p className="py-16 text-center text-sm text-subtle">Boundary map unavailable.</p>}
        </Card>
        <LatestAnalysis item={recent.items.find((a) => a.status === 'completed')} />
      </div>

      <Card className="mt-5" title="Recent analyses"
        action={<Link to="/history" className="text-xs text-forest underline decoration-rule-strong underline-offset-4 hover:decoration-forest">View all</Link>}>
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
          action={<Link to="/compare" className="text-xs text-forest underline decoration-rule-strong underline-offset-4 hover:decoration-forest">Compare</Link>}>
          <ul className="space-y-3">
            {models.models.map((m) => (
              <li key={m.key} className="flex items-start gap-3">
                <Boxes className={`mt-0.5 h-4 w-4 shrink-0 ${m.available ? 'text-forest' : 'text-subtle'}`} aria-hidden />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-2 text-sm">
                    <span className="truncate font-medium text-ink">{m.display_name}</span>
                    <span className={m.available ? 'text-xs text-ok' : 'text-xs text-bad'}>{m.available ? 'ready' : 'unavailable'}</span>
                  </div>
                  <p className="mt-0.5 text-xs text-muted">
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
            <div className={`flex h-10 w-10 items-center justify-center rounded-lg ${gpu ? 'bg-sage text-forest' : 'bg-warn/15 text-warn'}`}>
              <Cpu className="h-5 w-5" aria-hidden />
            </div>
            <div className="min-w-0">
              <div className="truncate text-sm font-semibold text-ink">{gpu ? system.compute.gpu_name : 'CPU (no CUDA device)'}</div>
              <div className="text-xs text-muted">
                {gpu ? `CUDA ${system.compute.cuda_version} · mixed precision ${system.compute.amp ? 'on' : 'off'}` : 'GPU acceleration unavailable — inference is slower'}
              </div>
            </div>
          </div>
          {gpu && system.compute.gpu_memory_total_mb != null && system.compute.gpu_memory_free_mb != null && (
            <div className="mt-4">
              <div className="mb-1 flex justify-between text-xs text-muted">
                <span>GPU memory in use</span>
                <span className="tabular">
                  {num(system.compute.gpu_memory_total_mb - system.compute.gpu_memory_free_mb)} / {num(system.compute.gpu_memory_total_mb)} MB
                </span>
              </div>
              <div className="h-2 overflow-hidden rounded-full bg-sage">
                <div className="h-full rounded-full bg-forest"
                  style={{ width: `${Math.min(100, ((system.compute.gpu_memory_total_mb - system.compute.gpu_memory_free_mb) / system.compute.gpu_memory_total_mb) * 100)}%` }} />
              </div>
            </div>
          )}
          <p className="mt-4 text-xs text-subtle">PyTorch {system.compute.torch} · Python {system.platform.python} · {system.platform.os}</p>
        </Card>

        <Card title="Runs per model" subtitle="All analyses stored in the database">
          {Object.keys(stats.by_model).length === 0 ? (
            <p className="text-sm text-muted">No analyses have been run yet.</p>
          ) : (
            <ul className="space-y-3">
              {models.models.map((m) => {
                const count = stats.by_model[m.key] ?? 0
                return (
                  <li key={m.key}>
                    <div className="mb-1 flex justify-between text-xs text-soft">
                      <span>{m.display_name}</span>
                      <span className="tabular">{count}</span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-sage">
                      <div className={`h-full rounded-full `}
                        style={{ width: `${stats.total ? (count / stats.total) * 100 : 0}%`, background: MODEL_COLORS[m.key] ?? '#5f6961' }} />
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
  const change = useTintedOverlay(item ? artifactUrl(item.id, 'mask') : null)
  if (!item) {
    return (
      <Card title="Latest analysis">
        <p className="py-16 text-center text-sm text-subtle">Nothing completed yet.</p>
      </Card>
    )
  }
  const found = full.data?.results?.location
  const geospatial = full.data?.results?.geospatial
  return (
    <Card title="Latest analysis" subtitle={dateTime(item.created_at)}
      action={<Link to={`/results/${item.id}`} className="text-xs text-forest underline decoration-rule-strong underline-offset-4 hover:decoration-forest">Open</Link>}>
      <div className="relative overflow-hidden rounded-2xl border border-rule">
        <img src={artifactUrl(item.id, 't2')} alt="Latest analysed image with predicted change in amber" className="aspect-[16/9] w-full object-cover" />
        {change.overlay && <img src={change.overlay} alt="" aria-hidden className="fade-in pixelated absolute inset-0 h-full w-full object-cover" style={{ opacity: 0.7 }} />}
      </div>
      <p className="mt-4 truncate text-sm font-semibold text-ink">{found?.primary_district ? `${found.primary_district}, ${found.primary_state}` : 'Location not available from imagery'}</p>
      <p className="tabular mt-1 text-sm text-muted">
        {pct(item.changed_fraction)} of pixels changed{geospatial ? ` · ${(geospatial.changed_area_m2 / 1e4).toFixed(2)} ha` : ''}
      </p>
    </Card>
  )
}
