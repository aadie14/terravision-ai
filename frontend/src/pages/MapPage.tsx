import { Cloud, Crosshair, Eraser, Play, Search, SquareDashed } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'

import { bboxSizeKm, GeoMap } from '../components/maps'
import { PairStage } from '../components/PairStage'
import { WorkspaceSkeleton } from '../components/Skeleton'
import { Steps } from '../components/Steps'
import { CHANGE_RGB, useTintedOverlay } from '../components/maskOverlay'
import { useToast } from '../components/Toasts'
import { Disclosure } from '../components/Disclosure'
import { Button, Card, cx, ErrorBanner, Field, inputClass, Tag, WarningList } from '../components/ui'
import { api, ApiError, artifactUrl } from '../lib/api'
import { dateTime, day, modelLabel } from '../lib/format'
import { markStarted } from '../lib/fresh'
import { loadPrefs, toApiError, useAsync } from '../lib/hooks'
import type { AnalysisSummary, BBox, Bounds, GeocodeResult, Scene, ScenePreview } from '../lib/types'

interface Window_ {
  start: string
  end: string
}

export function SatellitePanel() {
  const navigate = useNavigate()
  const { notify } = useToast()
  const base = useAsync(() => Promise.all([api.providers(), api.models(), api.config(), api.listAnalyses({ limit: 100, status: 'completed' })]), [])

  const geo = useAsync(() => Promise.all([api.regions(), api.boundaries()]), [])
  const [stateName, setStateName] = useState('')
  const [district, setDistrict] = useState('')
  const districts = useAsync(() => (stateName ? api.districts(stateName) : Promise.resolve(null)), [stateName])
  const [aoi, setAoi] = useState<BBox | null>(null)
  const [drawing, setDrawing] = useState(false)
  const [focus, setFocus] = useState<Bounds | BBox | null>(null)
  const [place, setPlace] = useState('')
  const [places, setPlaces] = useState<GeocodeResult[] | null>(null)
  const [geocoding, setGeocoding] = useState(false)
  const [provider, setProvider] = useState('earth_search')
  const [earlier, setEarlier] = useState<Window_>({ start: '2019-01-01', end: '2019-03-31' })
  const [later, setLater] = useState<Window_>({ start: '2025-01-01', end: '2025-03-31' })
  const [maxCloud, setMaxCloud] = useState(20)
  const [searching, setSearching] = useState(false)
  const [candidates, setCandidates] = useState<{ t1: Scene[]; t2: Scene[] } | null>(null)
  const [pick, setPick] = useState<{ t1: string | null; t2: string | null }>({ t1: null, t2: null })
  const [error, setError] = useState<ApiError | null>(null)
  const [running, setRunning] = useState(false)
  const [checking, setChecking] = useState(false)
  const checkCard = useRef<HTMLDivElement>(null)
  const [seen, setSeen] = useState<{ key: string; data: ScenePreview } | null>(null)
  const [shown, setShown] = useState<{ id: string; bounds: Bounds } | null>(null)
  const change = useTintedOverlay(shown ? artifactUrl(shown.id, 'map_overlay') : null, { source: 'layer' })

  // bring the check step into view once, when its images arrive
  useEffect(() => { checkCard.current?.scrollIntoView?.({ behavior: 'smooth', block: 'start' }) }, [seen])

  if (base.loading && !base.data) return <WorkspaceSkeleton label="Loading map services…" />
  if (base.error || !base.data) return <ErrorBanner error={base.error ?? 'No data'} onRetry={base.reload} title="Map services unavailable" />
  const [providers, models, config, completed] = base.data
  const georeferenced = completed.items.filter((a) => a.georeferenced)
  const activeProvider = providers.providers.find((p) => p.key === provider)
  const usableModels = models.models.filter((m) => m.available)
  const s2Models = usableModels.filter((m) => m.domain === 'sentinel2')
  const preferredKey = loadPrefs().defaultModel ?? models.default
  const preferredFamily = usableModels.find((m) => m.key === preferredKey)?.family ?? 'transformer'
  const model = (s2Models.find((m) => m.family === preferredFamily) ?? s2Models[0] ?? usableModels[0])?.key ?? ''
  const regionList = geo.data?.[0].regions ?? []
  const outlines = geo.data?.[1]
  const districtShapes = districts.data?.features ?? []
  const picked = districtShapes.find((f) => f.properties?.name === district)
  const boundary: GeoJSON.FeatureCollection | null = picked
    ? { type: 'FeatureCollection', features: [picked] }
    : outlines && stateName
      ? { type: 'FeatureCollection', features: outlines.features.filter((f) => f.properties?.name === stateName) }
      : (outlines ?? null)
  const focusOn = (bbox: number[]) => setFocus({ west: bbox[0], south: bbox[1], east: bbox[2], north: bbox[3] })
  const size = aoi ? bboxSizeKm(aoi) : null
  const sizeProblem = size
    ? Math.max(size.width, size.height) > config.satellite.max_aoi_km
      ? `Too large — each side must be at most ${config.satellite.max_aoi_km} km.`
      : Math.min(size.width, size.height) < config.satellite.min_aoi_km
        ? `Too small — each side must be at least ${config.satellite.min_aoi_km} km.`
        : null
    : null

  const geocode = async () => {
    if (place.trim().length < 2) return
    setGeocoding(true)
    try {
      const { results } = await api.geocode(place.trim())
      setPlaces(results)
      if (results.length === 0) notify('info', `No place found for “${place.trim()}”.`)
    } catch (err) {
      notify('error', toApiError(err).message)
    } finally {
      setGeocoding(false)
    }
  }

  const search = async () => {
    if (!aoi) return
    setSearching(true)
    setError(null)
    setCandidates(null)
    setPick({ t1: null, t2: null })
    try {
      const common = { provider, bbox: aoi, max_cloud_cover: maxCloud, limit: 8 }
      const [a, b] = await Promise.all([
        api.searchScenes({ ...common, start: earlier.start, end: earlier.end }),
        api.searchScenes({ ...common, start: later.start, end: later.end }),
      ])
      setCandidates({ t1: a.scenes, t2: b.scenes })
      const full = (s: Scene[]) => s.find((x) => x.aoi_coverage >= 0.99)?.id ?? null
      setPick({ t1: full(a.scenes), t2: full(b.scenes) })
    } catch (err) {
      setError(toApiError(err))
    } finally {
      setSearching(false)
    }
  }

  const request = () => ({
    provider, bbox: aoi!, t1_scene_id: pick.t1!, t2_scene_id: pick.t2!, model, ...(stateName ? { state: stateName } : {}),
  })
  const pairKey = JSON.stringify([provider, aoi, pick])
  const preview = seen?.key === pairKey ? seen.data : null
  const checkPair = async () => {
    if (!aoi || !pick.t1 || !pick.t2) return
    setChecking(true)
    setError(null)
    try {
      setSeen({ key: pairKey, data: await api.previewScenes(request()) })
    } catch (err) {
      setError(toApiError(err))
    } finally {
      setChecking(false)
    }
  }

  const run = async () => {
    if (!aoi || !pick.t1 || !pick.t2 || !model) return
    setRunning(true)
    setError(null)
    try {
      const created = await api.retrieveScenes(request())
      markStarted(created.id)
      navigate(`/results/${created.id}`)
    } catch (err) {
      const apiError = toApiError(err)
      setError(apiError)
      notify('error', apiError.message)
    } finally {
      setRunning(false)
    }
  }

  const showAnalysis = async (item: AnalysisSummary) => {
    if (shown?.id === item.id) {
      setShown(null)
      return
    }
    try {
      const res = await api.getResults(item.id)
      if (res.results.geospatial) {
        setShown({ id: item.id, bounds: res.results.geospatial.map_overlay_bounds })
        setFocus(res.results.geospatial.map_overlay_bounds)
      }
    } catch (err) {
      notify('error', toApiError(err).message)
    }
  }

  return (
    <>
      <Steps steps={[
        { label: 'Area', done: Boolean(aoi) && !sizeProblem },
        { label: 'Dates', done: Boolean(candidates) },
        { label: 'Scenes', done: Boolean(pick.t1 && pick.t2) },
        { label: 'Check and run', done: false },
      ]} />
      <div className="grid grid-cols-1 items-start gap-5 xl:grid-cols-[minmax(0,1fr)_380px]">
        <div className="min-w-0 space-y-5">
          <Card title="Area" subtitle="Choose a state or district, search a place, then draw the area to analyse">
            <div className="mb-3 flex flex-wrap gap-2">
            {regionList.length > 0 && (
              <div className="grid min-w-0 flex-[1_1_20rem] gap-2 sm:grid-cols-2">
                <select aria-label="State or Union Territory" className={inputClass} value={stateName}
                  onChange={(e) => {
                    setStateName(e.target.value)
                    setDistrict('')
                    const region = regionList.find((r) => r.name === e.target.value)
                    if (region) focusOn(region.bbox)
                  }}>
                  <option value="">India · all states and Union Territories</option>
                  {regionList.map((r) => <option key={r.name} value={r.name}>{r.name}{r.priority ? ' ★' : ''}</option>)}
                </select>
                <select aria-label="District" className={inputClass} value={district} disabled={!stateName}
                  onChange={(e) => {
                    setDistrict(e.target.value)
                    const found = districtShapes.find((f) => f.properties?.name === e.target.value)
                    if (found?.properties?.bbox) focusOn(found.properties.bbox)
                  }}>
                  <option value="">All districts</option>
                  {districtShapes.map((f) => <option key={f.properties?.name}>{f.properties?.name}</option>)}
                </select>
              </div>
            )}
            <div className="flex min-w-0 flex-[1_1_26rem] flex-wrap items-center gap-2">
              <form className="flex min-w-[200px] flex-1 gap-2" onSubmit={(e) => { e.preventDefault(); void geocode() }}>
                <input value={place} onChange={(e) => setPlace(e.target.value)} placeholder="Search a place"
                  aria-label="Search a place" className={inputClass} />
                <Button type="submit" aria-label="Search" className="px-3" loading={geocoding} disabled={place.trim().length < 2}><Search className="h-4 w-4" aria-hidden /></Button>
              </form>
              <Button variant={drawing ? 'primary' : 'secondary'} onClick={() => setDrawing((d) => !d)} aria-pressed={drawing}>
                <SquareDashed className="h-4 w-4" aria-hidden /> {drawing ? 'Drag on the map…' : 'Draw area'}
              </Button>
              {aoi && <Button variant="ghost" onClick={() => { setAoi(null); setCandidates(null) }}><Eraser className="h-4 w-4" aria-hidden /> Clear</Button>}
            </div>
            </div>
            {places && places.length > 0 && (
              <ul className="mb-3 divide-y divide-rule rounded-lg border border-rule text-sm">
                {places.map((p) => (
                  <li key={`${p.lat},${p.lon}`}>
                    <button type="button" className="flex w-full items-center gap-2 px-3 py-2 text-left text-soft hover:bg-sage/60"
                      onClick={() => { setFocus({ west: p.bbox[0], south: p.bbox[1], east: p.bbox[2], north: p.bbox[3] }); setPlaces(null) }}>
                      <Crosshair className="h-3.5 w-3.5 shrink-0 text-forest" aria-hidden /> <span className="truncate">{p.name}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
            <GeoMap aoi={aoi} drawing={drawing} focus={focus} boundary={boundary} boundaryLabel={picked ? 'District boundary' : stateName ? 'State boundary' : 'State boundaries'}
              legend={shown ? [{ label: 'Predicted change', color: `rgb(${CHANGE_RGB.join(' ')})`, kind: 'fill' }, { label: 'Later image', kind: 'image' }] : []}
              onDrawn={(bbox) => { setAoi(bbox); setDrawing(false); setCandidates(null) }}
              overlays={shown ? [
                { key: `t2-${shown.id}`, url: artifactUrl(shown.id, 'map_t2'), bounds: shown.bounds, opacity: 1 },
                ...(change.overlay ? [{ key: change.overlay, reveal: `change-${shown.id}`, url: change.overlay, bounds: shown.bounds, opacity: 0.8 }] : []),
              ] : []} />
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-soft">
              <span className="tabular">
                {aoi && size
                  ? `AOI ${size.width.toFixed(2)} × ${size.height.toFixed(2)} km · W ${aoi.west.toFixed(4)} S ${aoi.south.toFixed(4)} E ${aoi.east.toFixed(4)} N ${aoi.north.toFixed(4)}`
                  : 'No area selected — choose “Draw area” and drag a rectangle.'}
              </span>
              {sizeProblem && <span className="text-bad" role="alert">{sizeProblem}</span>}
            </div>
            <p className="mt-1 text-xs text-subtle">Basemap tiles are for navigation only; analysis always uses retrieved, georeferenced scenes.</p>
          </Card>

          <Disclosure title="Show earlier results on this map">
            {georeferenced.length === 0 ? (
              <p className="text-sm text-muted">No georeferenced analysis yet. Run one from this page or from the Sentinel-2 bundled sample.</p>
            ) : (
              <ul className="space-y-1.5">
                {georeferenced.map((item) => (
                  <li key={item.id} className="flex items-center justify-between gap-3 rounded-lg border border-rule px-3 py-2 text-sm">
                    <div className="min-w-0">
                      <div className="truncate text-ink">{item.name}</div>
                      <div className="text-xs text-subtle">{modelLabel(item.model_key)} · {dateTime(item.created_at)}</div>
                    </div>
                    <Button variant={shown?.id === item.id ? 'primary' : 'secondary'} onClick={() => void showAnalysis(item)} aria-pressed={shown?.id === item.id}>
                      {shown?.id === item.id ? 'Hide' : 'Show on map'}
                    </Button>
                  </li>
                ))}
              </ul>
            )}
          </Disclosure>
        </div>

        <div className="space-y-5">
          <Card title="Dates and imagery" subtitle="Sentinel-2 Level-2A, 10 m">
            <div className="space-y-4">
              <Field label="Imagery provider" htmlFor="provider" hint={activeProvider?.description}>
                <select id="provider" value={provider} onChange={(e) => { setProvider(e.target.value); setCandidates(null) }} className={inputClass}>
                  {providers.providers.map((p) => (
                    <option key={p.key} value={p.key}>{p.name}{p.requires_credentials && !p.configured ? ' — search only (no credentials)' : ''}</option>
                  ))}
                </select>
              </Field>
              {activeProvider && activeProvider.requires_credentials && !activeProvider.configured && (
                <p className="rounded-lg border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-soft">
                  Catalogue search works without an account, but image retrieval from this provider needs OAuth credentials
                  (TV_CDSE_CLIENT_ID / TV_CDSE_CLIENT_SECRET). Use Earth Search to run an analysis without an account.
                </p>
              )}
              <DateWindow label="Earlier period (T1)" value={earlier} onChange={setEarlier} />
              <DateWindow label="Later period (T2)" value={later} onChange={setLater} />
              <Field label={`Maximum cloud cover · ${maxCloud}%`} htmlFor="cloud">
                <input id="cloud" type="range" min={0} max={100} step={5} value={maxCloud} onChange={(e) => setMaxCloud(Number(e.target.value))} className="w-full accent-forest" />
              </Field>
              <Button variant="secondary" className="w-full" disabled={!aoi || Boolean(sizeProblem)} loading={searching} onClick={search}>
                <Search className="h-4 w-4" aria-hidden /> Find candidate scenes
              </Button>
            </div>
          </Card>

          {error && <ErrorBanner error={error} title="Satellite request failed" />}

          {candidates && (
            <Card className="settle-in" title="Candidate scenes" subtitle="Pick one scene per period · cloud cover is for the whole scene">
              <SceneList title="T1 · earlier" scenes={candidates.t1} selected={pick.t1} onSelect={(id) => setPick((p) => ({ ...p, t1: id }))} />
              <div className="my-4 border-t border-rule" />
              <SceneList title="T2 · later" scenes={candidates.t2} selected={pick.t2} onSelect={(id) => setPick((p) => ({ ...p, t2: id }))} />
              <Button className="mt-4 w-full py-2.5" loading={checking} disabled={!pick.t1 || !pick.t2 || Boolean(activeProvider?.requires_credentials && !activeProvider.configured)} onClick={checkPair}>
                Preview and check images
              </Button>
              <p className="mt-2 text-xs text-subtle">
                Runs {model ? modelLabel(model) : 'no available model'}
                {s2Models.length ? ', fine-tuned on OSCD Sentinel-2 urban change (10 m).' : '. No Sentinel-2 model is available, so the LEVIR-CD model is used and the result is flagged as out-of-distribution.'}
              </p>
            </Card>
          )}
        </div>
      </div>

      {preview && (
        <div ref={checkCard}>
        <Card className="settle-in mt-5" title="Check the pair" subtitle={`${preview.width} × ${preview.height} px at 10 m, aligned on one grid`}>
          <PairStage pixelated
            before={{ src: preview.t1.preview, alt: 'Before scene', label: 'T1 · before', detail: day(String(preview.t1.acquired)) }}
            after={{ src: preview.t2.preview, alt: 'After scene', label: 'T2 · after', detail: day(String(preview.t2.acquired)) }} />
          <div className="mt-2.5 grid gap-1 sm:grid-cols-2">
            {[preview.t1, preview.t2].map((item) => (
              <p key={item.scene_id} className="min-w-0 text-xs text-soft">
                Cloud {item.cloud_cover != null ? `${item.cloud_cover.toFixed(1)}%` : 'n/a'}
                <span className="block truncate font-mono text-[11px] text-subtle">{item.scene_id}</span>
              </p>
            ))}
          </div>
          {preview.location && (
            <p className="mt-3 text-sm text-soft">
              Covers {preview.location.districts.map((d) => `${d.name} (${d.percent.toFixed(0)}%)`).join(', ')} · {preview.location.states.map((v) => v.name).join(', ')}
            </p>
          )}
          {preview.warnings.length > 0 && <div className="mt-3"><WarningList warnings={preview.warnings} /></div>}
          <p className="mt-3 text-xs text-subtle">Source: Sentinel-2 Level-2A, found through {activeProvider?.name ?? provider}. It is global imagery, not an Indian training dataset.</p>
          <Button variant="primary" className="mt-4 w-full py-3" loading={running} disabled={!model} onClick={run}>
            <Play className="h-4 w-4" aria-hidden /> Run change detection
          </Button>
        </Card>
        </div>
      )}
    </>
  )
}

function DateWindow({ label, value, onChange }: { label: string; value: Window_; onChange: (w: Window_) => void }) {
  const id = label.replace(/\W+/g, '-').toLowerCase()
  return (
    <fieldset>
      <legend className="mb-1.5 eyebrow">{label}</legend>
      <div className="grid grid-cols-2 gap-2">
        <input type="date" aria-label={`${label} from`} id={`${id}-from`} value={value.start} max={value.end} min="2015-06-23"
          onChange={(e) => onChange({ ...value, start: e.target.value })} className={inputClass} />
        <input type="date" aria-label={`${label} to`} id={`${id}-to`} value={value.end} min={value.start}
          onChange={(e) => onChange({ ...value, end: e.target.value })} className={inputClass} />
      </div>
    </fieldset>
  )
}

function SceneList({ title, scenes, selected, onSelect }: { title: string; scenes: Scene[]; selected: string | null; onSelect: (id: string) => void }) {
  return (
    <div>
      <h3 className="mb-2 eyebrow">{title}</h3>
      {scenes.length === 0 ? (
        <p className="text-sm text-muted">No scene matches this period and cloud limit. Widen the dates or raise the cloud threshold.</p>
      ) : (
        <ul className="max-h-64 space-y-1.5 overflow-y-auto pr-1" role="radiogroup" aria-label={title}>
          {scenes.map((scene) => {
            const partial = scene.aoi_coverage < 0.99
            return (
              <li key={scene.id}>
                <button type="button" role="radio" aria-checked={selected === scene.id} disabled={partial} onClick={() => onSelect(scene.id)}
                  className={cx('flex w-full items-center gap-3 rounded-lg border px-2.5 py-2 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-50',
                    selected === scene.id ? 'border-forest bg-sage' : 'border-rule hover:border-forest')}>
                  {scene.thumbnail_url ? (
                    <img src={scene.thumbnail_url} alt="" loading="lazy" referrerPolicy="no-referrer" className="h-11 w-11 shrink-0 rounded object-cover" />
                  ) : <div className="h-11 w-11 shrink-0 rounded bg-sage" aria-hidden />}
                  <div className="min-w-0 flex-1">
                    <div className="text-sm font-medium text-ink">{scene.acquired.slice(0, 10)} <span className="text-xs font-normal text-muted">{scene.acquired.slice(11, 16)} UTC</span></div>
                    <div className="truncate font-mono text-[11px] text-subtle">{scene.id}</div>
                    <div className="mt-1 flex flex-wrap items-center gap-1.5">
                      <Tag><Cloud className="mr-1 inline h-3 w-3" aria-hidden />{scene.cloud_cover != null ? `${scene.cloud_cover.toFixed(1)}%` : 'n/a'}</Tag>
                      <Tag>{scene.platform ?? 'sentinel-2'}</Tag>
                      {scene.crs && <Tag>{scene.crs}</Tag>}
                      {partial && <Tag tone="warn">covers {Math.round(scene.aoi_coverage * 100)}% of AOI</Tag>}
                    </div>
                  </div>
                </button>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}
