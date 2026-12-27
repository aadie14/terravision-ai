import { Images, MapPin, Play, Satellite, Target, Upload } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'

import { FileDrop } from '../components/FileDrop'
import { LocationFields, NO_LOCATION } from '../components/LocationFields'
import { PairCheck } from '../components/PairCheck'
import { SatellitePanel } from './MapPage'
import { ModelSelect } from '../components/ModelSelect'
import { WorkspaceSkeleton } from '../components/Skeleton'
import { useToast } from '../components/Toasts'
import { Button, Card, cx, EmptyState, ErrorBanner, Field, PageHeader, Tag } from '../components/ui'
import { api, ApiError, sampleUrl } from '../lib/api'
import { DOMAIN_SHORT } from '../lib/format'
import { markStarted } from '../lib/fresh'
import { loadPrefs, toApiError, useAsync } from '../lib/hooks'
import type { Sample } from '../lib/types'

type Mode = 'satellite' | 'upload' | 'sample'

const HEADER = (
  <PageHeader title="New analysis" description="Choose where the imagery comes from, check the pair, then run change detection." />
)

export function NewAnalysisPage() {
  const navigate = useNavigate()
  const { notify } = useToast()
  const { data, error, loading, reload } = useAsync(() => Promise.all([api.models(), api.config(), api.samples()]), [])

  const [query] = useSearchParams()
  const asked = query.get('source')
  const [mode, setMode] = useState<Mode>(asked === 'upload' || asked === 'sample' ? asked : 'satellite')
  const [t1, setT1] = useState<File | null>(null)
  const [t2, setT2] = useState<File | null>(null)
  const [gt, setGt] = useState<File | null>(null)
  const [location, setLocation] = useState(NO_LOCATION)
  const [dates, setDates] = useState({ t1: '', t2: '' })
  const [minRegion, setMinRegion] = useState('')
  const [sampleId, setSampleId] = useState<string | null>(null)
  const [model, setModel] = useState<string>('')
  const [autoModel, setAutoModel] = useState(true)
  const [threshold, setThreshold] = useState(0.5)
  const [submitting, setSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState<ApiError | null>(null)

  useEffect(() => {
    if (!data) return
    const [models, config] = data
    const preferred = loadPrefs().defaultModel ?? models.default
    const usable = models.models.filter((m) => m.available)
    setModel((usable.find((m) => m.key === preferred) ?? usable[0])?.key ?? '')
    setThreshold(config.inference.default_threshold)
  }, [data])

  // Each checkpoint carries a threshold selected on its validation split; use it when the model changes.
  useEffect(() => {
    if (!data) return
    const ckpt = data[0].models.find((m) => m.key === model)?.checkpoint
    setThreshold(ckpt?.threshold ?? data[1].inference.default_threshold)
  }, [model, data])

  if (loading && !data) return <>{HEADER}<WorkspaceSkeleton label="Loading models and samples…" tabs /></>
  if (error || !data) return <ErrorBanner error={error ?? 'No data'} onRetry={reload} title="Cannot prepare a new analysis" />
  const [models, config, samples] = data
  const anyModel = models.models.some((m) => m.available)
  const auto = mode === 'upload' && autoModel
  const ready = (auto || Boolean(model)) && (mode === 'upload' ? Boolean(t1 && t2) : Boolean(sampleId))

  const submit = async () => {
    setSubmitting(true)
    setSubmitError(null)
    try {
      const created =
        mode === 'upload'
          ? await api.uploadAnalysis({
              t1: t1!, t2: t2!, groundTruth: gt, ...(auto ? {} : { model, threshold }),
              ...(location.state ? { state: location.state } : {}), ...(location.district ? { district: location.district } : {}),
              ...(location.place.trim() ? { place: location.place.trim() } : {}),
              ...(Number(location.pixelSize) > 0 ? { pixelSizeM: Number(location.pixelSize) } : {}),
              ...(dates.t1 ? { t1Date: dates.t1 } : {}), ...(dates.t2 ? { t2Date: dates.t2 } : {}),
              ...(Number(minRegion) > 0 ? { minRegionPixels: Math.round(Number(minRegion)) } : {}),
            })
          : await api.analyseSample(sampleId!, model, threshold)
      notify('success', 'Analysis queued — inference is starting.')
      markStarted(created.id)
      navigate(`/results/${created.id}`)
    } catch (err) {
      const apiError = toApiError(err)
      setSubmitError(apiError)
      notify('error', apiError.message)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <>
      {HEADER}

      <div className="mb-5 grid gap-3 md:grid-cols-3" role="tablist" aria-label="Input mode">
        {([
          ['satellite', 'Fetch Sentinel-2', 'Pick a place in India and two periods (needs internet)', Satellite],
          ['upload', 'Upload images', 'GeoTIFF for location and area; PNG or JPEG also work', Upload],
          ['sample', 'Bundled samples', 'Ready-made pairs, some with ground truth', Images],
        ] as const).map(([key, label, hint, Icon]) => (
          <button key={key} type="button" role="tab" aria-selected={mode === key} aria-label={label} onClick={() => setMode(key)}
            className={cx('surface group flex items-center gap-4 p-4 text-left transition-colors duration-200', mode === key ? '!border-forest ring-1 ring-forest' : 'hover:!border-forest')}>
            <span className={cx('flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl transition-colors duration-200', mode === key ? 'bg-forest text-ivory' : 'bg-sage text-soft group-hover:text-forest')}>
              <Icon className="h-5 w-5" aria-hidden />
            </span>
            <span>
              <span className="block text-sm font-semibold text-ink">{label}</span>
              <span className="block text-xs text-muted">{hint}</span>
            </span>
          </button>
        ))}
      </div>

      {mode === 'satellite' ? <div className="fade-in"><SatellitePanel /></div> : (
      <div key={mode} className="fade-in grid gap-4 xl:grid-cols-[minmax(0,1fr)_380px]">
        <div className="space-y-4">
          {mode === 'upload' ? (
            <Card title="Image pair" subtitle={`PNG, JPEG or GeoTIFF · ${config.upload.min_image_side}–${config.upload.max_image_side}px per side · up to ${config.upload.max_file_mb} MB each`}>
              <div className="grid gap-4 md:grid-cols-3">
                <FileDrop label="T1 · earlier image" file={t1} onChange={(f) => { setT1(f); setSubmitError(null) }} accept={config.upload.allowed_extensions} maxMb={config.upload.max_file_mb} />
                <FileDrop label="T2 · later image" file={t2} onChange={(f) => { setT2(f); setSubmitError(null) }} accept={config.upload.allowed_extensions} maxMb={config.upload.max_file_mb} />
                <FileDrop label="Ground-truth mask" optional hint="Binary change mask, same size as the images" file={gt} onChange={setGt}
                  accept={config.upload.allowed_extensions} maxMb={config.upload.max_file_mb} />
              </div>
              <ul className="mt-4 list-disc space-y-1 pl-5 text-xs text-muted">
                <li>Plain images must already be co-registered and have identical dimensions — mismatched pairs are rejected.</li>
                <li>GeoTIFFs keep their CRS; a T2 raster on a different grid is reprojected onto T1 when the footprints overlap ≥ 90%.</li>
                <li>Accuracy metrics (F1, IoU…) are only computed when you provide a ground-truth mask.</li>
              </ul>
            </Card>
          ) : (
            <Card title="Bundled samples" subtitle="Demonstration pairs shipped with the project — provenance and licence shown for each">
              {samples.samples.length === 0 ? (
                <EmptyState icon={<Images className="h-8 w-8" />} title="No samples installed">
                  Run <code className="font-mono text-soft">python scripts/build_samples.py</code> to create them.
                </EmptyState>
              ) : (
                <div className="grid gap-3 md:grid-cols-2">
                  {samples.samples.map((s) => (
                    <SampleCard key={s.id} sample={s} selected={sampleId === s.id} onSelect={() => {
                      setSampleId(s.id)
                      // pick the model trained for this imagery (same family as the current choice when possible)
                      const family = models.models.find((m) => m.key === model)?.family
                      const match = models.models
                        .filter((m) => m.available && m.domain === s.domain)
                        .sort((a, b) => Number(b.family === family) - Number(a.family === family))[0]
                      if (match) setModel(match.key)
                    }} />
                  ))}
                </div>
              )}
            </Card>
          )}
          {mode === 'upload' && (
            <>
              <Card title="Acquisition dates and noise filter" subtitle="Optional. Dates are printed in the report">
                <div className="grid gap-3 md:grid-cols-3">
                  {([['t1', 'Before image date'], ['t2', 'After image date']] as const).map(([key, label]) => (
                    <label key={key} className="text-xs text-muted">{label}
                      <input type="date" value={dates[key]} onChange={(e) => setDates((d) => ({ ...d, [key]: e.target.value }))}
                        className="mt-1 w-full rounded-lg border border-control bg-paper px-3 py-2 text-sm text-ink" />
                    </label>
                  ))}
                  <label className="text-xs text-muted">Ignore regions smaller than (pixels)
                    <input type="number" min="0" step="1" placeholder="0 (keep all)" value={minRegion} onChange={(e) => setMinRegion(e.target.value)}
                      className="mt-1 w-full rounded-lg border border-control bg-paper px-3 py-2 text-sm text-ink" />
                  </label>
                </div>
              </Card>
              {t1 && t2 && !submitError && <PairCheck t1={t1} t2={t2} />}
              <LocationFields value={location} onChange={setLocation} />
            </>
          )}
          {submitError && <ErrorBanner error={submitError} title="The analysis could not be started" />}
        </div>

        <div className="space-y-4">
          <Card title="Model">
            {anyModel ? (
              <>
                {mode === 'upload' && (
                  <label className="mb-3 flex cursor-pointer items-start gap-2 rounded-lg border border-rule-strong bg-paper p-3 text-sm text-soft">
                    <input type="checkbox" checked={autoModel} onChange={(e) => setAutoModel(e.target.checked)} className="mt-0.5 accent-forest" />
                    <span>
                      Choose the model automatically from the imagery
                      <span className="mt-0.5 block text-xs text-muted">
                        GeoTIFFs with 10 m pixels use a Sentinel-2 model; other images use a LEVIR-CD model. The model&apos;s
                        validation-selected threshold is used.
                      </span>
                    </span>
                  </label>
                )}
                <div className={auto ? 'pointer-events-none opacity-40' : undefined} aria-disabled={auto}>
                  <ModelSelect models={models.models} value={model} onChange={setModel} />
                </div>
                <p className="mt-3 text-xs text-subtle">
                  LEVIR-CD models expect 0.5 m aerial imagery; Sentinel-2 models expect 10 m Sentinel-2 true colour.
                  A mismatch is flagged on the result page.
                </p>
              </>
            ) : (
              <ErrorBanner error="No model has a trained checkpoint. Train one with `python -m ml.train` first." title="No model available" />
            )}
          </Card>
          <Card title="Decision threshold">
            {auto && <p className="mb-3 text-xs text-muted">Automatic mode uses the chosen model&apos;s own threshold; adjust it afterwards on the results page.</p>}
            <Field label={`Change probability ≥ ${threshold.toFixed(2)}`} htmlFor="threshold"
              hint="Pixels above this probability are marked as change. Defaults to the value selected on the model's validation split; it can be adjusted again on the results page.">
              <input id="threshold" type="range" min={0.05} max={0.95} step={0.05} value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))} className="w-full accent-forest" />
            </Field>
          </Card>
          <Button variant="primary" className="w-full py-3" disabled={!ready} loading={submitting} onClick={submit}>
            <Play className="h-4 w-4" aria-hidden /> Run change detection
          </Button>
          {!ready && (
            <p className="text-center text-xs text-subtle">
              {mode === 'upload' ? 'Select a T1 and a T2 image to continue.' : 'Select a sample to continue.'}
            </p>
          )}
        </div>
      </div>
      )}
    </>
  )
}

function SampleCard({ sample, selected, onSelect }: { sample: Sample; selected: boolean; onSelect: () => void }) {
  return (
    <button type="button" onClick={onSelect} aria-pressed={selected}
      className={cx('rounded-xl border p-3 text-left transition-colors',
        selected ? 'border-forest bg-sage' : 'border-rule-strong bg-paper hover:border-forest')}>
      <div className="grid grid-cols-2 gap-1.5">
        <img src={sampleUrl(sample.id, 't1')} alt={`${sample.name} T1`} loading="lazy" className="aspect-square w-full rounded-md object-cover" />
        <img src={sampleUrl(sample.id, 't2')} alt={`${sample.name} T2`} loading="lazy" className="aspect-square w-full rounded-md object-cover" />
      </div>
      <div className="mt-2.5 text-sm font-medium text-ink">{sample.name}</div>
      <div className="mt-1.5 flex flex-wrap gap-1.5">
        <Tag>sample data</Tag>
        {sample.has_ground_truth && <Tag tone="accent"><Target className="mr-1 inline h-3 w-3" aria-hidden />ground truth</Tag>}
        {sample.georeferenced && <Tag tone="accent"><MapPin className="mr-1 inline h-3 w-3" aria-hidden />georeferenced</Tag>}
        <Tag>{DOMAIN_SHORT[sample.domain] ?? sample.domain}</Tag>
      </div>
      <p className="mt-2 line-clamp-3 text-xs text-muted">{sample.description}</p>
      {sample.attribution && <p className="mt-1.5 line-clamp-2 text-[11px] text-subtle">{sample.attribution}</p>}
    </button>
  )
}
