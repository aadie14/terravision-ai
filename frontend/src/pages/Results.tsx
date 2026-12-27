import { Download, FileText, Layers, MapPin, RefreshCw, Repeat } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'

import { AnalysisTable } from '../components/AnalysisTable'
import { CompareSlider } from '../components/CompareSlider'
import { GeoMap } from '../components/maps'
import { Disclosure } from '../components/Disclosure'
import { Finding, Masthead } from '../components/Finding'
import { LayerViewer } from '../components/LayerViewer'
import { CHANGE_RGB, OUTLINE_RGB, useTintedOverlay } from '../components/maskOverlay'
import { Mark } from '../components/Mark'
import { ScanViewer } from '../components/ScanViewer'
import { SectionHead } from '../components/Section'
import { ResultSkeleton, TableSkeleton } from '../components/Skeleton'
import { useToast } from '../components/Toasts'
import {
  Button, Card, cx, EmptyState, ErrorBanner, Field, KeyValue, Meter, PageHeader, StatCard, StatusBadge, WarningList,
} from '../components/ui'
import { api, artifactUrl, downloadUrl } from '../lib/api'
import { imageDates } from '../lib/findings'
import { area, dateTime, modelLabel, num, params, pct, seconds } from '../lib/format'
import { markStarted, prefersReducedMotion, takeStarted } from '../lib/fresh'
import { loadPrefs, toApiError, useAsync } from '../lib/hooks'
import { canCrossfade, crossfade } from '../lib/motion'
import type { AnalysisDetail, AnalysisResults, Bounds, Metrics, ModelInfo } from '../lib/types'

const CHANGE = `rgb(${CHANGE_RGB.join(' ')})`
const FAST_POLL_MS = 250
const FAST_POLLS = 40

const centre = (b: Bounds) => {
  const lat = (b.south + b.north) / 2
  const lon = (b.west + b.east) / 2
  return `${Math.abs(lat).toFixed(4)}° ${lat < 0 ? 'S' : 'N'}, ${Math.abs(lon).toFixed(4)}° ${lon < 0 ? 'W' : 'E'}`
}

/** Keep the whole image in view next to the figures, whatever its proportions. */
const frame = (width: number | null, height: number | null) =>
  width && height ? { maxWidth: `max(18rem, calc(74vh * ${(width / height).toFixed(4)}))` } : undefined

export function ResultsIndexPage() {
  const { data, error, loading, reload } = useAsync(() => api.listAnalyses({ limit: 25 }), [], 6000)
  return (
    <>
      <PageHeader eyebrow="Archive" title="Change detection results" description="Open an analysis to inspect its change mask, overlay, metrics and downloads." />
      {loading && !data ? <TableSkeleton label="Loading results…" /> : error && !data ? <ErrorBanner error={error} onRetry={reload} /> : data && data.items.length ? (
        <Card><AnalysisTable items={data.items} /></Card>
      ) : (
        <EmptyState icon={<Layers className="h-8 w-8" />} title="No results yet" action={<Link to="/new"><Button variant="primary">New analysis</Button></Link>}>
          Results appear here as soon as an analysis has been started.
        </EmptyState>
      )}
    </>
  )
}

export function ResultsPage() {
  const { id = '' } = useParams()
  const [detail, setDetail] = useState<AnalysisDetail | null>(null)
  const [results, setResults] = useState<AnalysisResults | null>(null)
  const [fresh, setFresh] = useState(false)
  const [error, setError] = useState<ReturnType<typeof toApiError> | null>(null)

  // Poll the analysis until it reaches a terminal state, then fetch the full results once.
  useEffect(() => {
    let cancelled = false
    let timer: ReturnType<typeof setTimeout> | undefined
    let polls = 0
    setDetail(null)
    setResults(null)
    setError(null)
    const tick = async () => {
      try {
        const d = await api.getAnalysis(id)
        if (cancelled) return
        if (d.status === 'completed') {
          const r = await api.getResults(id)
          if (cancelled) return
          // new only if this page watched it finish, or it was started in this tab and has not been shown yet
          setFresh(takeStarted(id) || polls > 0)
          setResults(r)
        } else if (d.status !== 'failed') {
          // most runs take well under a second: look often at first, so the result is not kept waiting
          timer = setTimeout(tick, polls++ < FAST_POLLS ? FAST_POLL_MS : 1000)
        }
        setDetail(d)
      } catch (err) {
        if (!cancelled) setError(toApiError(err))
      }
    }
    void tick()
    return () => {
      cancelled = true
      if (timer) clearTimeout(timer)
    }
  }, [id])

  if (error) {
    return (
      <>
        <PageHeader title="Analysis" />
        <ErrorBanner error={error} title={error.status === 404 ? 'Analysis not found' : 'Could not load the analysis'} />
        <div className="mt-4"><Link to="/history" className="text-sm text-forest underline decoration-rule-strong underline-offset-4 hover:decoration-forest">Back to history</Link></div>
      </>
    )
  }
  if (!detail) return <ResultSkeleton />

  if (detail.status === 'failed') {
    return (
      <>
        <PageHeader title={detail.name || 'Analysis'} description={<StatusBadge status="failed" />} />
        <ErrorBanner error={detail.error_message ?? 'The analysis failed.'} title={`Analysis failed${detail.error_code ? ` (${detail.error_code})` : ''}`} />
        <WarningBlock detail={detail} />
      </>
    )
  }
  if (!results) {
    return (
      <>
        <PageHeader eyebrow="Change detection report" title={detail.name || 'Analysis'} description={<StatusBadge status={detail.status} />} />
        <div className={STAGE}>
          <Card title="Image pair" subtitle={detail.status === 'queued' ? 'Waiting to be analysed' : 'The model is comparing the two dates'}>
            <div className="mx-auto" style={frame(detail.width, detail.height)}>
              <ScanViewer before={artifactUrl(id, 't1')} after={artifactUrl(id, 't2')} width={detail.width} height={detail.height} running={detail.status === 'running'} />
            </div>
          </Card>
          <div className="border-t border-ink/60 pt-4" aria-live="polite">
            <Mark working className="mb-5 h-14 w-14" />
            <p className="font-serif text-2xl font-medium leading-snug text-ink">
              {detail.status === 'queued' ? 'Waiting for the inference worker…' : `Running ${modelLabel(detail.model_key)} inference…`}
            </p>
            <p className="mt-2 text-sm text-muted">
              {detail.width}×{detail.height}px · sliding-window tiles · this page updates automatically
            </p>
            <div className="mt-6 h-0.5 w-full overflow-hidden bg-sage" role="progressbar" aria-label="Analysis in progress">
              <div className="progress-indeterminate h-full w-1/3 bg-forest" />
            </div>
          </div>
        </div>
        <WarningBlock detail={detail} />
      </>
    )
  }
  return <ResultsView key={id} initial={results} fresh={fresh} />
}

function WarningBlock({ detail }: { detail: AnalysisDetail }) {
  const warnings = detail.inputs.warnings ?? []
  return warnings.length ? <div className="mt-4"><WarningList warnings={warnings} /></div> : null
}

/** Image on the left, figures and controls beside it. Shared by the running and the finished state, so the image stays put. */
const STAGE = 'grid items-start gap-x-8 gap-y-6 xl:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]'

const VIEW_TITLES: Record<View, string> = {
  slider: 'Before and after.', layers: 'Layers.', side: 'Side by side.', overlay: 'Overlay.', mask: 'Change mask.', confidence: 'Confidence.',
  uncertainty: 'Uncertainty.', truth: 'Ground truth.', map: 'Change map.',
}

type View = 'layers' | 'slider' | 'side' | 'overlay' | 'mask' | 'confidence' | 'uncertainty' | 'truth' | 'map'

function ResultsView({ initial, fresh }: { initial: AnalysisResults; fresh: boolean }) {
  const navigate = useNavigate()
  const { notify } = useToast()
  const [data, setData] = useState(initial)
  const [view, setView] = useState<View>('slider')
  const [opacity, setOpacity] = useState(() => loadPrefs().overlayOpacity)
  const [threshold, setThreshold] = useState(initial.results.threshold)
  const [version, setVersion] = useState(0)
  const [updating, setUpdating] = useState(false)
  const [showOverlay, setShowOverlay] = useState(true)
  const [intro, setIntro] = useState(() => fresh && !prefersReducedMotion()) // the one-time reveal; any interaction ends it
  const models = useAsync(() => api.models(), [])
  const boundaries = useAsync(() => (view === 'map' ? api.boundaries() : Promise.resolve(null)), [view === 'map'])
  const debounce = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)

  const { analysis, results } = data
  const id = analysis.id
  const has = (name: string) => analysis.artifacts.includes(name)
  const url = (name: string) => artifactUrl(id, name, version)
  const input = (name: string) => artifactUrl(id, name) // does not depend on the threshold: never reloaded
  const { overlay, failed: overlayFailed } = useTintedOverlay(url('mask'), { keep: true })
  const { overlay: outline } = useTintedOverlay(has('outline') && view === 'layers' ? url('outline') : null, { source: 'layer', rgb: OUTLINE_RGB, halo: false, keep: true })
  const { overlay: mapOverlay } = useTintedOverlay(results.geospatial && view === 'map' ? url('map_overlay') : null, { source: 'layer', keep: true })
  const regionsSeen = useRef<{ text: string; data: GeoJSON.FeatureCollection } | null>(null)
  const polygons = useAsync<GeoJSON.FeatureCollection | null>(async () => {
    if (!has('regions_geojson')) return null
    try {
      const response = await fetch(url('regions_geojson'))
      if (!response.ok) return null
      const text = await response.text()
      // a new threshold often gives the same regions: hand back the same object, and the map has nothing to redraw
      if (regionsSeen.current?.text !== text) regionsSeen.current = { text, data: JSON.parse(text) as GeoJSON.FeatureCollection }
      return regionsSeen.current.data
    } catch {
      return null // no outlines rather than those of the previous threshold
    }
  }, [id, version])

  const applyThreshold = (value: number, minRegion?: number) => {
    setIntro(false)
    setThreshold(value)
    if (debounce.current) clearTimeout(debounce.current)
    debounce.current = setTimeout(async () => {
      setUpdating(true)
      try {
        const next = await api.setThreshold(id, value, minRegion)
        setData(next)
        setVersion((v) => v + 1)
      } catch (err) {
        notify('error', toApiError(err).message)
        setThreshold(results.threshold)
      } finally {
        setUpdating(false)
      }
    }, 350)
  }
  useEffect(() => () => { if (debounce.current) clearTimeout(debounce.current) }, [])

  const views = useMemo(() => {
    const list: [View, string][] = [['slider', 'Before / after'], ['layers', 'Layers and zoom'], ['side', 'Side by side'], ['overlay', 'Overlay'], ['mask', 'Change mask'], ['confidence', 'Confidence']]
    if (has('uncertainty')) list.push(['uncertainty', 'Uncertainty'])
    if (results.has_ground_truth) list.push(['truth', 'Ground truth'])
    if (results.geospatial) list.push(['map', 'Map'])
    return list
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [results.has_ground_truth, results.geospatial, analysis.artifacts])

  const dates = imageDates(data)
  const change = `Amber marks predicted change at threshold ${results.threshold.toFixed(2)}.`
  const caption: Record<View, string> = {
    slider: `${dates.t1 ?? 'The earlier image'} against ${dates.t2 ?? 'the later image'}. ${change}`,
    layers: `Every layer on one pixel grid. ${change}`,
    side: `The same ground on both dates. ${change}`,
    overlay: `Predicted change on the later image. ${change}`,
    mask: 'The binary result: white pixels are predicted change, black pixels are not.',
    confidence: 'Probability of change for each pixel, before the threshold is applied.',
    uncertainty: 'Where the model was least decided.',
    truth: 'The labelled change beside the errors of the prediction.',
    map: `Predicted change in its place on the ground. ${change}`,
  }
  const warnings = analysis.inputs.warnings ?? []

  return (
    <>
      <PageHeader
        eyebrow={`Change detection report · No. ${id.slice(0, 8)}`}
        title={analysis.name || 'Analysis'}
        description={
          <span className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <StatusBadge status={analysis.status} />
            <span>{dateTime(analysis.created_at)}</span>
            {results.georeferenced && <span className="flex items-center gap-1 text-forest"><MapPin className="h-3.5 w-3.5" aria-hidden />georeferenced</span>}
          </span>
        }
        actions={<RerunMenu analysisId={id} currentModel={results.model.key} models={models.data?.models ?? []}
          onStarted={(newId) => { markStarted(newId); navigate(`/results/${newId}`) }} />}
      />

      <Masthead data={data} fresh={fresh} />

      {warnings.length > 0 && <div className="mb-6"><WarningList warnings={warnings} /></div>}

      <div className="space-y-8">
        {/* Read in this order on a phone; on a wide screen the imagery takes the left column */}
        <div className={cx(STAGE, 'xl:grid-rows-[auto_1fr]')}>
        <div className="xl:col-start-2 xl:row-start-1">
      <Finding data={data} color={CHANGE} fresh={fresh} />
      {results.metrics ? (
        <div className={cx('mt-3 grid grid-cols-2 gap-x-5', fresh && 'arrive')}>
          <StatCard label="F1-score" tone="ok" meter={results.metrics.f1} meterColor="var(--color-ok)" value={pct(results.metrics.f1)} hint="vs the ground-truth mask you supplied" />
          <StatCard label="IoU" tone="ok" meter={results.metrics.iou} meterColor="var(--color-ok)" value={pct(results.metrics.iou)} hint="intersection over union" />
        </div>
      ) : <p className="text-xs text-subtle">No ground-truth mask, so precision, recall, F1 and IoU are unavailable.</p>}
        </div>
        <Card className="xl:col-start-1 xl:row-span-2 xl:row-start-1"
          title="Visual comparison"
          action={updating ? <span className="flex items-center gap-1.5 text-xs text-muted"><RefreshCw className="h-3.5 w-3.5 animate-spin" aria-hidden />updating</span> : undefined}
        >
          <div className="mb-3 flex flex-wrap gap-x-1 gap-y-1.5" role="tablist" aria-label="Result view">
            {views.map(([key, label]) => (
              <button key={key} type="button" role="tab" aria-selected={view === key} onClick={() => { if (key !== view) crossfade(() => { setIntro(false); setView(key) }) }}
                className={cx('glow rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors',
                  view === key ? 'bg-sage text-forest' : 'text-soft hover:bg-sage/60')}>
                {label}
              </button>
            ))}
          </div>

          <div className="result-stage">
          <div key={view} className={cx('mx-auto', !intro && !canCrossfade() && 'fade-in')} style={['side', 'truth', 'map'].includes(view) ? undefined : frame(results.image.width, results.image.height)}>
          {view === 'layers' && (
            <LayerViewer before={input('t1')} after={input('t2')} layers={[
              { key: 'overlay', label: 'Change overlay (amber)', src: overlay ?? '', on: true, opacity },
              { key: 'outline', label: 'Region boundaries', src: outline ?? '', on: true, wipe: true },
              { key: 'mask', label: 'Binary mask', src: url('mask'), opacity },
              { key: 'probability', label: 'Probability', src: input('confidence'), opacity },
              ...(has('uncertainty') ? [{ key: 'uncertainty', label: 'Uncertainty', src: input('uncertainty'), opacity }] : []),
            ]} />
          )}
          {view === 'slider' && (
            <CompareSlider before={input('t1')} after={input('t2')} overlay={showOverlay && overlay ? { src: overlay, opacity } : null}
              intro={intro} introReady={overlay !== null || overlayFailed} onIntroEnd={() => setIntro(false)} />
          )}
          {view === 'side' && (
            <div className="grid gap-3 sm:grid-cols-2">
              <Figure src={input('t1')} caption="T1 · before" />
              <Figure src={input('t2')} caption="T2 · after" overlay={showOverlay && overlay ? { src: overlay, opacity } : null} />
            </div>
          )}
          {view === 'overlay' && <Figure src={input('t2')} caption="T2 with predicted change" overlay={overlay ? { src: overlay, opacity } : null} />}
          {view === 'mask' && <Figure src={url('mask')} caption={`Binary change mask · threshold ${results.threshold.toFixed(2)}`} pixelated />}
          {view === 'confidence' && (
            <>
              <Figure src={input('confidence')} caption="Change probability (model confidence)" />
              <div className="mt-2 flex items-center gap-2 text-xs text-muted">
                <span>0.0</span>
                <div className="h-2 flex-1 rounded-full" style={{ background: 'linear-gradient(90deg,#000004,#420a68,#932667,#dd513a,#fca50a,#fcffa4)' }} />
                <span>1.0</span>
              </div>
            </>
          )}
          {view === 'uncertainty' && (
            <>
              <Figure src={input('uncertainty')} caption="Uncertainty: entropy of the change probability (bright = probability near 0.5)" />
              <p className="mt-2 text-xs text-subtle">Derived from the model&apos;s own probabilities, which are not calibrated.</p>
            </>
          )}
          {view === 'truth' && has('ground_truth') && (
            <div className="grid gap-3 sm:grid-cols-2">
              <Figure src={input('ground_truth')} caption="Ground-truth mask" pixelated />
              <div>
                <Figure src={url('error_map')} caption="Prediction vs ground truth" pixelated />
                <div className="mt-2 flex flex-wrap gap-3 text-xs text-soft">
                  <Legend color="#2ecc71" label="true positive" />
                  <Legend color="#ff3b5c" label="false positive" />
                  <Legend color="#3498db" label="false negative" />
                </div>
              </div>
            </div>
          )}
          {view === 'map' && results.geospatial && (
            <>
              <div className="map-plate"><GeoMap
                focus={results.geospatial.map_overlay_bounds}
                polygons={showOverlay ? polygons.data : null}
                polygonsReveal={`regions-${id}`}
                boundary={boundaries.data}
                boundaryLabel="State boundaries"
                legend={[
                  ...(showOverlay ? [{ label: 'Predicted change', color: CHANGE, kind: 'fill' as const }] : []),
                  ...(has('map_t2') ? [{ label: 'Later image', kind: 'image' as const }] : []),
                ]}
                overlays={[
                  ...(has('map_t2') ? [{ key: 't2', url: input('map_t2'), bounds: results.geospatial.map_overlay_bounds, opacity: 1 }] : []),
                  ...(showOverlay && mapOverlay ? [{ key: mapOverlay, reveal: `change-${id}`, url: mapOverlay, bounds: results.geospatial.map_overlay_bounds, opacity }] : []),
                ]}
              /></div>
              <dl className="mt-4 grid grid-cols-2 gap-x-5 gap-y-3 lg:grid-cols-4">
                {([
                  ['Centre', centre(results.geospatial.bounds_wgs84)],
                  ['Footprint', `${results.geospatial.footprint_area_km2.toFixed(2)} km²`],
                  ['Changed', `${(results.geospatial.changed_area_m2 / 1e6).toFixed(2)} km²`],
                  ['Projection', results.geospatial.crs],
                ] as const).map(([k, v]) => <div key={k}><dt className="eyebrow">{k}</dt><dd className="tabular mt-1 text-sm text-ink">{v}</dd></div>)}
              </dl>
              <p className="mt-3 text-xs text-subtle">
                Imagery and mask are reprojected from {results.geospatial.crs} to Web Mercator for display. The basemap is for orientation only.
              </p>
            </>
          )}

          </div>
          <p className="mt-4 border-t border-rule pt-3 text-sm leading-relaxed text-soft"><span className="mr-2 font-serif font-semibold text-ink">{VIEW_TITLES[view]}</span>{caption[view]}</p>
          </div>
        </Card>
        <section className="border-t border-rule pt-5" aria-label="Adjust the result">
          <div className="grid gap-5">
            <Field label={`Threshold · ${threshold.toFixed(2)}`} htmlFor="res-threshold" hint="Re-thresholds the stored probability map; no new inference is run.">
              <input id="res-threshold" type="range" min={0.05} max={0.95} step={0.01} value={threshold}
                onChange={(e) => applyThreshold(Number(e.target.value))} className="w-full accent-forest" />
            </Field>
            <Field label={`Overlay opacity · ${Math.round(opacity * 100)}%`} htmlFor="res-opacity"
              hint={<label className="inline-flex cursor-pointer items-center gap-1.5"><input type="checkbox" checked={showOverlay} onChange={(e) => setShowOverlay(e.target.checked)} className="accent-forest" /> <span className="h-2.5 w-2.5 rounded-sm" style={{ background: CHANGE }} aria-hidden /> show change overlay</label>}>
              <input id="res-opacity" type="range" min={0} max={1} step={0.05} value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))} className="w-full accent-forest" />
            </Field>
          </div>
          <label className="mt-5 flex flex-wrap items-center gap-2 text-xs text-soft">
            Ignore changed regions smaller than
            <select aria-label="Minimum region size" value={results.min_region_pixels ?? 0}
              onChange={(e) => applyThreshold(threshold, Number(e.target.value))}
              className="rounded-md border border-control bg-paper px-2 py-1">
              {[...new Set([0, 5, 10, 25, 50, 100, results.min_region_pixels ?? 0])].sort((x, y) => x - y).map((v) => (
                <option key={v} value={v}>{v === 0 ? 'nothing (keep all)' : `${v} pixels`}</option>
              ))}
            </select>
          </label>
        </section>
        </div>

        <section className="pt-8" aria-labelledby="record">
        <SectionHead id="record" title="Supporting record">Where the images came from, how the result was computed, and the files to check or reuse it.</SectionHead>
        <div className="grid items-start gap-4 lg:grid-cols-2 2xl:grid-cols-3">
          <Card title="Report">
            <a href={`/api/analyses/${id}/report`} download
              className="glow glow-dark flex items-center justify-center gap-2 rounded-lg bg-forest px-3 py-2.5 text-sm font-semibold text-ivory hover:bg-forest-deep">
              <FileText className="h-4 w-4" aria-hidden /> Download PDF report
            </a>
            <p className="mt-2 text-xs text-subtle">Imagery, change overlay and mask, statistics, model, uncertainty and limitations.</p>
          </Card>

          <LocationCard analysis={analysis} results={results} />
          <ImageryCard analysis={analysis} results={results} />

          <Disclosure title="Model information" open>
            <KeyValue rows={[
              ['Model', results.model.display_name],
              ['Family', results.model.family],
              ['Parameters', params(results.model.parameters)],
              ['Checkpoint', <span key="v" className="font-mono text-xs">{results.model.checkpoint.version}</span>],
              ['Trained on', results.model.checkpoint.trained_on ?? 'n/a'],
              ['Validation F1', pct(results.model.checkpoint.val_f1)],
              ['Tile / overlap', `${results.inference.tile_size}px / ${results.inference.tile_overlap}px · ${results.inference.tiles} tiles`],
              ['Processing time', `${seconds(results.inference.seconds)} on ${results.inference.device.toUpperCase()}`],
            ]} />
          </Disclosure>

          {results.metrics ? <MetricsCard metrics={results.metrics} /> : (
            <Card title="Accuracy metrics">
              <p className="text-sm text-muted">
                No ground-truth mask was provided, so precision, recall, F1 and IoU cannot be computed. The figures above are
                descriptive statistics of the prediction only.
              </p>
            </Card>
          )}

          {results.geospatial && (
            <Disclosure title="Geographic information" open>
              <KeyValue rows={[
                ['State / UT', results.region?.state ?? 'not recorded'],
                ['CRS', results.geospatial.crs],
                ['Pixel size', `${results.geospatial.resolution[0].toFixed(2)} × ${results.geospatial.resolution[1].toFixed(2)} ${results.geospatial.crs_units}`],
                ['Footprint', area(results.geospatial.footprint_area_m2)],
                ['Changed area', `${(results.geospatial.changed_area_m2 / 1e4).toFixed(2)} ha · ${(results.geospatial.changed_area_m2 / 1e6).toFixed(4)} km²`],
                ['Regions', `${num(results.geospatial.region_count)}${results.geospatial.regions_truncated ? ' (truncated)' : ''}`],
              ]} />
              <p className="mt-3 text-xs text-subtle">Area: {results.geospatial.area_method}.</p>
            </Disclosure>
          )}
          {!results.geospatial && (
            <Card title="Geospatial">
              <p className="text-sm text-muted">
                The input images carry no spatial reference, so no map position, GeoTIFF export or real-world area is reported.
              </p>
            </Card>
          )}

          <Disclosure title="Limitations">
            <ul className="list-disc space-y-1.5 pl-4 text-xs text-soft">
              <li>Predicted change only; not verified on the ground and not validated on Indian ground truth.</li>
              <li>Binary change: it does not say what changed.</li>
              <li>Seasons, water levels, shadows, clouds and mis-registration can appear as change. Clouds are not masked.</li>
              <li>Probabilities and uncertainty are model outputs and have not been calibrated.</li>
            </ul>
          </Disclosure>

          <Disclosure title="Downloads" open>
            <div className="grid gap-2">
              {([
                ['mask', 'Change mask (PNG)'],
                ['overlay', 'Overlay (PNG)'],
                ['probability', 'Probability map (PNG)'],
                ['results', 'Results (JSON)'],
                ['mask_geotiff', 'Change mask (GeoTIFF)'],
                ['regions_geojson', 'Change regions (GeoJSON)'],
              ] as const).filter(([name]) => has(name)).map(([name, label]) => (
                <a key={name} href={downloadUrl(id, name)} download
                  className="flex items-center justify-between rounded-lg border border-rule-strong bg-paper px-3 py-2 text-sm text-ink hover:border-forest">
                  {label} <Download className="h-4 w-4 text-muted" aria-hidden />
                </a>
              ))}
            </div>
            <p className="mt-3 text-xs text-subtle">Exported overlays and the PDF report mark change in red.</p>
            {!results.georeferenced && <p className="mt-3 text-xs text-subtle">GeoTIFF and GeoJSON exports require georeferenced input.</p>}
          </Disclosure>
        </div>
        </section>
      </div>
    </>
  )
}

function LocationCard({ analysis, results }: { analysis: AnalysisDetail; results: AnalysisResults['results'] }) {
  const found = results.location
  const declared = analysis.inputs.location
  if (!found) {
    return (
      <Card title="Location">
        <p className="text-sm text-soft">Not available from the imagery: no georeferencing.</p>
        {(declared?.state || declared?.place) && (
          <p className="mt-2 text-xs text-muted">Declared by the user, not verified: {[declared.place, declared.district, declared.state].filter(Boolean).join(', ')}</p>
        )}
      </Card>
    )
  }
  const list = (items: typeof found.districts) => items.map((d) => `${d.name} (${d.percent.toFixed(1)}%)`).join(', ') || 'not available'
  const b = found.bbox
  return (
    <Card title="Location">
      <KeyValue rows={[
        ['State / UT', list(found.states)],
        ['District', list(found.districts)],
        ['Sub-district', list(found.subdistricts)],
        ['Centre', `${found.centre.lat.toFixed(5)}° N, ${found.centre.lon.toFixed(5)}° E`],
        ['Latitude', `${b.south.toFixed(5)}° to ${b.north.toFixed(5)}°`],
        ['Longitude', `${b.west.toFixed(5)}° to ${b.east.toFixed(5)}°`],
      ]} />
      <p className="mt-3 text-xs text-subtle">Identified from the image georeferencing. Percentages are shares of the image footprint. {found.boundary_data}.</p>
    </Card>
  )
}

function ImageryCard({ analysis, results }: { analysis: AnalysisDetail; results: AnalysisResults['results'] }) {
  const inputs = analysis.inputs as AnalysisDetail['inputs'] & { t1_scene?: SceneMeta; t2_scene?: SceneMeta; attribution?: string }
  const scene = (m: SceneMeta) => `${String(m.acquired).slice(0, 10)} · cloud ${m.cloud_cover != null ? `${m.cloud_cover.toFixed(1)}%` : 'n/a'}`
  const rows: [string, string][] = inputs.t1_scene && inputs.t2_scene
    ? [['Product', 'Sentinel-2 Level-2A (10 m)'], ['Retrieved through', inputs.t1_scene.provider_name ?? 'Earth Search'],
       ['Before', scene(inputs.t1_scene)], ['After', scene(inputs.t2_scene)]]
    : [['Source', analysis.source === 'sample' ? 'Bundled sample' : 'Uploaded files'],
       ['Before date', inputs.t1_date ?? 'not supplied'], ['After date', inputs.t2_date ?? 'not supplied']]
  rows.push(['Image size', `${results.image.width} × ${results.image.height} px`])
  return (
    <Card title="Imagery source">
      <KeyValue rows={rows} />
      {inputs.attribution && <p className="mt-3 text-xs text-subtle">{inputs.attribution}</p>}
    </Card>
  )
}

interface SceneMeta { acquired?: string; cloud_cover?: number | null; provider_name?: string }

function Figure({ src, caption, overlay, pixelated }: { src: string; caption: string; overlay?: { src: string; opacity: number } | null; pixelated?: boolean }) {
  return (
    <figure>
      <div className="relative overflow-hidden rounded-xl border border-rule bg-well">
        <img src={src} alt={caption} className={cx('block w-full', pixelated && 'pixelated')} />
        {overlay && <img src={overlay.src} alt="" aria-hidden className="pixelated pointer-events-none absolute inset-0 h-full w-full" style={{ opacity: overlay.opacity }} />}
      </div>
      <figcaption className="mt-1.5 text-xs text-muted">{caption}</figcaption>
    </figure>
  )
}

function Legend({ color, label }: { color: string; label: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span className="h-2.5 w-2.5 rounded-sm" style={{ background: color }} /> {label}
    </span>
  )
}

function MetricsCard({ metrics }: { metrics: Metrics }) {
  const [[tn, fp], [fn, tp]] = metrics.confusion_matrix.matrix
  return (
    <Card title="Accuracy vs ground truth" subtitle="Change class, pixel level">
      <dl className="space-y-3 text-sm">
        {([['Precision', metrics.precision], ['Recall', metrics.recall], ['F1-score', metrics.f1], ['IoU', metrics.iou], ['Pixel accuracy', metrics.accuracy]] as const).map(([label, value]) => (
          <div key={label}>
            <div className="flex justify-between"><dt className="text-muted">{label}</dt><dd className="tabular text-ink">{pct(value)}</dd></div>
            {value !== null && <Meter value={value} color="var(--color-ok)" />}
          </div>
        ))}
      </dl>
      {metrics.undefined.length > 0 && (
        <p className="mt-2 text-xs text-warn">
          {metrics.undefined.join(', ')} undefined for this pair (zero denominator — e.g. no change pixels in prediction and/or ground truth).
        </p>
      )}
      <table className="tabular mt-4 w-full border-separate border-spacing-1 text-center text-xs" aria-label="Confusion matrix">
        <thead>
          <tr><th /><th className="font-medium text-muted">Pred: no change</th><th className="font-medium text-muted">Pred: change</th></tr>
        </thead>
        <tbody>
          <tr><th className="pr-1 text-right font-medium text-muted">True: no change</th>
            <td className="rounded bg-sage px-2 py-2">{num(tn)}<div className="text-[10px] text-muted">TN</div></td>
            <td className="rounded bg-bad/15 px-2 py-2">{num(fp)}<div className="text-[10px] text-muted">FP</div></td></tr>
          <tr><th className="pr-1 text-right font-medium text-muted">True: change</th>
            <td className="rounded bg-info/15 px-2 py-2">{num(fn)}<div className="text-[10px] text-muted">FN</div></td>
            <td className="rounded bg-ok/15 px-2 py-2">{num(tp)}<div className="text-[10px] text-muted">TP</div></td></tr>
        </tbody>
      </table>
    </Card>
  )
}

function RerunMenu({ analysisId, currentModel, models, onStarted }: {
  analysisId: string
  currentModel: string
  models: ModelInfo[]
  onStarted: (id: string) => void
}) {
  const { notify } = useToast()
  const [busy, setBusy] = useState<string | null>(null)
  const domain = models.find((m) => m.key === currentModel)?.domain
  const others = models.filter((m) => m.key !== currentModel && m.available && m.domain === domain)
  if (!others.length) return null
  return (
    <>
      {others.map((m) => (
        <Button key={m.key} loading={busy === m.key} onClick={async () => {
          setBusy(m.key)
          try {
            const created = await api.rerun(analysisId, m.key)
            notify('info', `Re-running with ${m.display_name}.`)
            onStarted(created.id)
          } catch (err) {
            notify('error', toApiError(err).message)
          } finally {
            setBusy(null)
          }
        }}>
          <Repeat className="h-4 w-4" aria-hidden /> Re-run with {m.display_name}
        </Button>
      ))}
    </>
  )
}
