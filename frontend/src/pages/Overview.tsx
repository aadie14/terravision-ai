import { Activity, ArrowRight, Cpu, Layers, MapPin, Maximize, Percent, PlusCircle } from 'lucide-react'
import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'

import { AnalysisTable } from '../components/AnalysisTable'
import { Disclosure } from '../components/Disclosure'
import { IndiaMap } from '../components/IndiaMap'
import { Bone, DashboardSkeleton } from '../components/Skeleton'
import { Button, Card, EmptyState, ErrorBanner, Meter, StatCard } from '../components/ui'
import { useTintedOverlay } from '../components/maskOverlay'
import { Counter, Reveal } from '../components/motion'
import { SettledImage } from '../components/PairStage'
import { api, artifactUrl, sampleUrl } from '../lib/api'
import { dateTime, day, DOMAIN_SHORT, FIRST_SAMPLE, MODEL_COLORS, num, pct } from '../lib/format'
import type { AnalysisSummary, ModelInfo, Sample, Stats } from '../lib/types'
import { useAsync } from '../lib/hooks'

/** Set straight on the page, so the contour lines behind it stay visible. */
function Hero({ children }: { children?: ReactNode }) {
  return (
    <section className="mb-12 grid grid-cols-1 items-center gap-x-12 gap-y-9 pt-2 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)]">
      <div>
      <p className="eyebrow">Geospatial intelligence · India</p>
      <h1 className="mt-4 text-balance font-serif text-4xl font-medium leading-[1.08] tracking-tight text-ink sm:text-[3.4rem]">See what changed on the ground, district by district.</h1>
      <p className="mt-5 max-w-2xl text-[1.0625rem] leading-relaxed text-soft">Compare two Sentinel-2 or uploaded images of the same place. TerraVision marks predicted change, measures it and names the location from the image coordinates.</p>
      <div className="mt-8 flex flex-wrap gap-3">
        <Link to="/new"><Button variant="primary" className="px-5 py-2.5"><PlusCircle className="h-4 w-4" aria-hidden /> New analysis</Button></Link>
        <Link to="/history"><Button className="px-5 py-2.5">Open history <ArrowRight className="h-4 w-4 transition-transform duration-200 group-hover/btn:translate-x-0.5" aria-hidden /></Button></Link>
      </div>
      </div>
      {children ?? <Bone className="aspect-[3/2] w-full" />}
    </section>
  )
}

export function OverviewPage() {
  const { data, error, loading, reload } = useAsync(
    () => Promise.all([api.stats(), api.models(), api.system(), api.listAnalyses({ limit: 8 })]),
    [],
    8000,
  )

  const samples = useAsync(() => api.samples().catch(() => null), [])
  const geo = useAsync(() => api.boundaries().catch(() => null), [])

  if (loading && !data) return <><Hero /><DashboardSkeleton /></>
  if (error && !data) return <ErrorBanner error={error} onRetry={reload} title="Dashboard unavailable" />
  if (!data) return null
  const [stats, models, system, recent] = data
  const available = models.models.filter((m) => m.available)
  const latest = recent.items.find((a) => a.status === 'completed')
  const pairs = samples.data?.samples ?? []
  const gpu = system.compute.device === 'cuda'

  return (
    <>
      <Hero>{latest ? <LatestAnalysis item={latest} /> : samples.loading ? undefined : <ReadyPair sample={pairs.find((s) => s.id === FIRST_SAMPLE) ?? pairs[0]} />}</Hero>
      {error && <div className="mb-4"><ErrorBanner error={error} onRetry={reload} title="Live refresh failed — showing last known data" /></div>}

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <StatCard label="Total analyses" value={<Counter value={stats.total} format={num} />} icon={<Layers className="h-4 w-4" />}
          hint={`${num(stats.completed)} completed${stats.in_progress ? ` · ${stats.in_progress} in progress` : ''}`} />
        <StatCard label="Total changed area" tone="accent" icon={<Maximize className="h-4 w-4" />}
          value={stats.analyses_with_area ? <Counter value={(stats.total_changed_area_m2 ?? 0) / 1e6} format={(v) => `${v.toFixed(2)} km²`} /> : 'n/a'}
          hint={stats.analyses_with_area ? `predicted, summed over ${stats.analyses_with_area} georeferenced run${stats.analyses_with_area === 1 ? "" : "s"} (repeats count again)` : 'no georeferenced analysis yet'} />
        <StatCard label="Mean changed share" icon={<Percent className="h-4 w-4" />}
          value={stats.mean_changed_percent != null ? <Counter value={stats.mean_changed_percent} format={(v) => `${v.toFixed(2)}%`} /> : 'n/a'}
          hint={stats.last_changed_percent != null ? `mean share per run · latest ${stats.last_changed_percent.toFixed(2)}%` : 'no completed analyses yet'} />
        <StatCard label="Geographic coverage" icon={<MapPin className="h-4 w-4" />} value={<><Counter value={stats.districts_covered?.length ?? 0} format={num} /> {stats.districts_covered?.length === 1 ? 'district' : 'districts'}</>}
          hint={stats.states_covered?.length ? stats.states_covered.join(', ') : '36 states and UTs supported'} />
      </div>

      <div className="mt-8 grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
        <Card title="Indian geographic coverage" subtitle={stats.states_covered?.length ? 'Highlighted: states with a completed analysis' : 'States light up once analysed'}>
          <Reveal className="grid items-center gap-6 md:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
            {geo.data?.features ? <IndiaMap shapes={geo.data} highlighted={stats.states_covered ?? []} />
              : geo.loading ? <Bone className="h-[26rem] w-full" /> : <p className="py-16 text-center text-sm text-subtle">Boundary map unavailable.</p>}
            <Coverage stats={stats} />
          </Reveal>
        </Card>
        <ModelAccuracy models={models.models} />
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
      <Reveal className="grid gap-4 lg:grid-cols-3">
        <StatCard label="Failed" value={num(stats.failed)} tone={stats.failed ? 'bad' : 'default'} hint="analyses that did not finish" />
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
                <div className="bar h-full rounded-full bg-forest"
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
                      <div className="bar h-full rounded-full"
                        style={{ width: `${stats.total ? (count / stats.total) * 100 : 0}%`, background: MODEL_COLORS[m.key] ?? '#5f6961' }} />
                    </div>
                  </li>
                )
              })}
            </ul>
          )}
        </Card>
      </Reveal>
      </Disclosure>
    </>
  )
}

const FRAME = 'tilt group relative block overflow-hidden rounded-xl bg-well'
const CAPTION = 'absolute inset-x-0 bottom-0 flex items-end justify-between gap-4 bg-gradient-to-t from-well/95 via-well/70 to-transparent px-5 pb-4 pt-16 text-ivory'
const OPEN = 'flex shrink-0 items-center gap-1.5 text-sm underline decoration-ivory/40 underline-offset-4 group-hover:decoration-ivory'

/** The newest real result. The whole picture opens it. */
function LatestAnalysis({ item }: { item: AnalysisSummary }) {
  const full = useAsync(() => api.getResults(item.id).catch(() => null), [item.id])
  const change = useTintedOverlay(artifactUrl(item.id, 'mask'))
  const found = full.data?.results?.location
  const geospatial = full.data?.results?.geospatial
  return (
    <Link to={`/results/${item.id}`} aria-label="Open the latest analysis" className={FRAME}>
      <SettledImage key={item.id} src={artifactUrl(item.id, 't2')} alt="Latest analysed image with predicted change in amber" className="aspect-[3/2] w-full object-cover" />
      {change.overlay && <img src={change.overlay} alt="" aria-hidden className="fade-in pixelated absolute inset-0 h-full w-full object-cover" style={{ opacity: 0.7 }} />}
      <span className="registration" aria-hidden />
      <span className={CAPTION}>
        <span className="min-w-0">
          <span className="block text-xs text-ivory/80">Latest analysis · {dateTime(item.created_at)}</span>
          <span className="mt-1 block font-serif text-xl leading-snug">{found?.primary_district ? `${found.primary_district}, ${found.primary_state}` : 'Location not available from imagery'}</span>
          <span className="tabular mt-0.5 block text-sm text-ivory/90">
            {pct(item.changed_fraction)} of pixels changed{geospatial ? ` · ${(geospatial.changed_area_m2 / 1e4).toFixed(2)} ha` : ''}
          </span>
        </span>
        <span className={OPEN}>Open <ArrowRight className="h-4 w-4" aria-hidden /></span>
      </span>
    </Link>
  )
}

/** Before the first run: a bundled pair, one date on each side of the line. Nothing here is a result. */
function ReadyPair({ sample }: { sample?: Sample }) {
  if (!sample) return <div className="hidden xl:block" />
  return (
    <Link to="/new" aria-label="Open the bundled image pair" className={FRAME}>
      <SettledImage src={sampleUrl(sample.id, 't2')} alt="Bundled satellite pair, later image" className="aspect-[3/2] w-full object-cover" />
      <span className="absolute inset-0" style={{ clipPath: 'inset(0 50% 0 0)' }}>
        <SettledImage src={sampleUrl(sample.id, 't1')} alt="Bundled satellite pair, earlier image" className="h-full w-full object-cover" />
      </span>
      <span className="absolute inset-y-0 left-1/2 w-0.5 -translate-x-1/2 bg-paper" aria-hidden />
      {([['left-3', sample.t1_date, 'Before'], ['right-3', sample.t2_date, 'After']] as const).map(([side, date, label]) => (
        <span key={label} className={`absolute top-3 rounded bg-well/80 px-2 py-0.5 text-xs text-ivory ${side}`}>{date ? day(date) : label}</span>
      ))}
      <span className={CAPTION}>
        <span className="min-w-0">
          <span className="block text-xs text-ivory/80">Bundled pair · ready to run, works offline</span>
          <span className="mt-1 block font-serif text-xl leading-snug">{sample.name}</span>
        </span>
        <span className={OPEN}>Open <ArrowRight className="h-4 w-4" aria-hidden /></span>
      </span>
    </Link>
  )
}

function Coverage({ stats }: { stats: Stats }) {
  const states = stats.states_covered ?? []
  const districts = stats.districts_covered ?? []
  return (
    <div>
      <h3 className="eyebrow">States and UTs</h3>
      <p className="mt-1.5 font-serif text-xl leading-snug text-ink">{states.length ? states.join(', ') : 'None yet'}</p>
      <h3 className="eyebrow mt-6">Districts</h3>
      {districts.length ? (
        <ul className="mt-1.5 max-h-44 space-y-1 overflow-y-auto text-sm text-soft">{districts.map((d) => <li key={d}>{d}</li>)}</ul>
      ) : <p className="mt-1.5 text-sm text-muted">Run a georeferenced pair to place it on the map.</p>}
      <p className="mt-6 text-xs leading-relaxed text-muted">Located from image coordinates using the bundled boundaries, without internet.</p>
    </div>
  )
}

/** Measured on held-out test data, grouped by imagery because scores on different datasets cannot be compared. */
function ModelAccuracy({ models }: { models: ModelInfo[] }) {
  const domains = [...new Set(models.map((m) => m.domain))]
  return (
    <Card title="How far to trust it" subtitle="F1 on held-out test data, by kind of imagery"
      action={<Link to="/compare" className="text-xs text-forest underline decoration-rule-strong underline-offset-4 hover:decoration-forest">Compare</Link>}>
      <Reveal className="space-y-7">
        {domains.map((domain) => (
          <section key={domain}>
            <h3 className="eyebrow">{DOMAIN_SHORT[domain] ?? domain}</h3>
            <ul className="mt-3 space-y-4">
              {models.filter((m) => m.domain === domain).map((m) => (
                <li key={m.key}>
                  <div className="flex items-baseline justify-between gap-3 text-sm">
                    <span className="min-w-0 text-ink">{m.display_name}</span>
                    <span className="tabular shrink-0 font-serif text-lg text-ink">{m.available ? pct(m.benchmark?.f1, 1) : <span className="font-sans text-xs text-bad">unavailable</span>}</span>
                  </div>
                  {m.benchmark?.f1 != null && <Meter value={m.benchmark.f1} color={MODEL_COLORS[m.key]} />}
                  <p className="tabular mt-1.5 text-xs text-muted">
                    {m.benchmark?.f1 != null ? `IoU ${pct(m.benchmark.iou, 1)} · ${m.benchmark.dataset ?? 'test'} test split` : m.available ? 'Not benchmarked yet' : (m.unavailable_reason ?? 'No checkpoint')}
                  </p>
                </li>
              ))}
            </ul>
          </section>
        ))}
      </Reveal>
    </Card>
  )
}
