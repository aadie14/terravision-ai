import { Images, Play, Satellite, Upload } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'

import { FileDrop } from '../components/FileDrop'
import { LocationFields, NO_LOCATION } from '../components/LocationFields'
import { PairCheck } from '../components/PairCheck'
import { PairStage, SettledImage } from '../components/PairStage'
import { SatellitePanel } from './MapPage'
import { ModelSelect } from '../components/ModelSelect'
import { WorkspaceSkeleton } from '../components/Skeleton'
import { Steps } from '../components/Steps'
import { useToast } from '../components/Toasts'
import { Button, Card, cx, EmptyState, ErrorBanner, Field, inputClass, PageHeader, Tag } from '../components/ui'
import { api, ApiError, sampleUrl } from '../lib/api'
import { day, DOMAIN_SHORT, modelLabel } from '../lib/format'
import { markStarted } from '../lib/fresh'
import { loadPrefs, toApiError, useAsync } from '../lib/hooks'
import type { ModelInfo, Sample } from '../lib/types'

type Mode = 'satellite' | 'upload' | 'sample'

/** Works offline, shows Indian imagery and runs in about a second, so it is ready to go when the page opens. */
const FIRST_SAMPLE = 'sentinel2-bengaluru-north'
const firstSample = (samples: Sample[]) => samples.find((s) => s.id === FIRST_SAMPLE) ?? samples[0]

/** The model trained for this kind of imagery, from the family the user prefers when there is one. */
function matchingModel(models: ModelInfo[], sample: Sample | undefined, preferred: string): string {
  const usable = models.filter((m) => m.available)
  const fallback = usable.find((m) => m.key === preferred) ?? usable[0]
  const matches = usable.filter((m) => m.domain === sample?.domain)
  return (matches.find((m) => m.family === fallback?.family) ?? matches[0] ?? fallback)?.key ?? ''
}

const HEADER = (
  <PageHeader title="New analysis" description="Choose where the imagery comes from, check the pair, then run change detection." />
)

export function NewAnalysisPage() {
  const navigate = useNavigate()
  const { notify } = useToast()
  const { data, error, loading, reload } = useAsync(() => Promise.all([api.models(), api.config(), api.samples()]), [])

  const [query] = useSearchParams()
  const asked = query.get('source')
  const [mode, setMode] = useState<Mode>(asked === 'upload' || asked === 'satellite' ? asked : 'sample')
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
  const [previews, setPreviews] = useState<{ t1: File; t2: File; urls: { t1: string; t2: string } } | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState<ApiError | null>(null)

  useEffect(() => {
    if (!data) return
    const [models, config, samples] = data
    const sample = samples.samples.find((s) => s.id === sampleId) ?? firstSample(samples.samples)
    if (sample) setSampleId(sample.id)
    setModel(matchingModel(models.models, mode === 'sample' ? sample : undefined, loadPrefs().defaultModel ?? models.default))
    setThreshold(config.inference.default_threshold)
    // eslint-disable-next-line react-hooks/exhaustive-deps -- picking a sample sets its model itself
  }, [data, mode])

  // Each checkpoint carries a threshold selected on its validation split; use it when the model changes.
  useEffect(() => {
    if (!data) return
    const ckpt = data[0].models.find((m) => m.key === model)?.checkpoint
    setThreshold(ckpt?.threshold ?? data[1].inference.default_threshold)
  }, [model, data])

  if (loading && !data) return <>{HEADER}<WorkspaceSkeleton label="Loading models and samples…" tabs pair /></>
  if (error || !data) return <ErrorBanner error={error ?? 'No data'} onRetry={reload} title="Cannot prepare a new analysis" />
  const [models, config, samples] = data
  const anyModel = models.models.some((m) => m.available)
  const auto = mode === 'upload' && autoModel
  const ready = (auto || Boolean(model)) && (mode === 'upload' ? Boolean(t1 && t2) : Boolean(sampleId))

  const sample = mode === 'sample' ? samples.samples.find((s) => s.id === sampleId) : undefined
  const checked = previews && previews.t1 === t1 && previews.t2 === t2 ? previews.urls : null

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

      <div className="surface mb-6 grid sm:grid-cols-3" role="tablist" aria-label="Input mode">
        {([
          ['sample', 'Bundled samples', 'Ready to run, works offline', Images],
          ['upload', 'Upload images', 'GeoTIFF, PNG or JPEG pair', Upload],
          ['satellite', 'Fetch Sentinel-2', 'Any place in India, needs internet', Satellite],
        ] as const).map(([key, label, hint, Icon]) => (
          <button key={key} type="button" role="tab" aria-selected={mode === key} aria-label={label} onClick={() => setMode(key)}
            className={cx('source-tab flex items-center gap-3.5 px-5 py-3.5 text-left transition-colors duration-200', mode === key ? 'bg-sage' : 'hover:bg-sage/50')}>
            <Icon className={cx('h-5 w-5 shrink-0', mode === key ? 'text-forest' : 'text-muted')} aria-hidden />
            <span className="min-w-0">
              <span className="block text-sm font-semibold text-ink">{label}</span>
              <span className="block truncate text-xs text-muted">{hint}</span>
            </span>
          </button>
        ))}
      </div>

      {mode === 'satellite' ? <div className="fade-in"><SatellitePanel /></div> : (
      <div key={mode} className="fade-in">
        <Steps steps={[
          { label: 'Image pair', done: mode === 'upload' ? Boolean(t1 && t2) : Boolean(sample) },
          { label: 'Model', done: anyModel && (auto || Boolean(model)) },
          { label: 'Run', done: false },
        ]} />
        <div className="grid grid-cols-1 items-start gap-5 xl:grid-cols-[minmax(0,1fr)_380px]">
        <div className="min-w-0 space-y-5">
          {mode === 'upload' ? (
            <Card title="Image pair" subtitle={`PNG, JPEG or GeoTIFF · ${config.upload.min_image_side}–${config.upload.max_image_side}px per side · up to ${config.upload.max_file_mb} MB each`}>
              <div className="grid gap-4 sm:grid-cols-2">
                <FileDrop label="T1 · earlier image" file={t1} onChange={(f) => { setT1(f); setSubmitError(null) }} accept={config.upload.allowed_extensions} maxMb={config.upload.max_file_mb} checkedPreview={checked?.t1} />
                <FileDrop label="T2 · later image" file={t2} onChange={(f) => { setT2(f); setSubmitError(null) }} accept={config.upload.allowed_extensions} maxMb={config.upload.max_file_mb} checkedPreview={checked?.t2} />
              </div>
              <div className="mt-5 grid gap-5 border-t border-rule pt-5 md:grid-cols-[15rem_minmax(0,1fr)]">
                <FileDrop label="Ground-truth mask" optional compact hint="Binary mask, same size as the images" file={gt} onChange={setGt}
                  accept={config.upload.allowed_extensions} maxMb={config.upload.max_file_mb} />
                <ul className="list-disc space-y-1.5 self-center pl-5 text-xs leading-relaxed text-muted">
                  <li>Plain images must already be co-registered and have identical dimensions — mismatched pairs are rejected.</li>
                  <li>GeoTIFFs keep their CRS; a T2 raster on a different grid is reprojected onto T1 when the footprints overlap ≥ 90%.</li>
                  <li>Accuracy metrics (F1, IoU…) are only computed when you provide a ground-truth mask.</li>
                </ul>
              </div>
            </Card>
          ) : (
            <Card title="Image pair" subtitle="Demonstration pairs shipped with the project — provenance and licence shown for each">
              {!sample ? (
                <EmptyState icon={<Images className="h-8 w-8" />} title="No samples installed">
                  Run <code className="font-mono text-soft">python scripts/build_samples.py</code> to create them.
                </EmptyState>
              ) : (
                <>
                  <SampleStage sample={sample} />
                  <h3 className="eyebrow mb-2.5 mt-6">{samples.samples.length > 1 ? `Choose a pair · ${samples.samples.length} available` : 'Bundled pair'}</h3>
                  <div className="grid gap-2.5 md:grid-cols-2">
                    {[...samples.samples].sort((a, b) => Number(b.id === FIRST_SAMPLE) - Number(a.id === FIRST_SAMPLE)).map((s) => (
                      <SampleCard key={s.id} sample={s} selected={sampleId === s.id} onSelect={() => {
                        setSampleId(s.id)
                        setModel(matchingModel(models.models, s, model))
                      }} />
                    ))}
                  </div>
                </>
              )}
            </Card>
          )}
          {mode === 'upload' && (
            <>
              {t1 && t2 && !submitError && <PairCheck t1={t1} t2={t2} onPreviews={(urls) => setPreviews({ t1, t2, urls })} />}
              <Card title="Acquisition dates and noise filter" subtitle="Optional. Dates are printed in the report">
                <div className="grid gap-3 md:grid-cols-3">
                  {([['t1', 'Before image date'], ['t2', 'After image date']] as const).map(([key, label]) => (
                    <label key={key} className="text-xs text-muted">{label}
                      <input type="date" value={dates[key]} onChange={(e) => setDates((d) => ({ ...d, [key]: e.target.value }))}
                        className={cx(inputClass, 'mt-1')} />
                    </label>
                  ))}
                  <label className="text-xs text-muted">Ignore regions smaller than (pixels)
                    <input type="number" min="0" step="1" placeholder="0 (keep all)" value={minRegion} onChange={(e) => setMinRegion(e.target.value)}
                      className={cx(inputClass, 'mt-1')} />
                  </label>
                </div>
              </Card>
              <LocationFields value={location} onChange={setLocation} />
            </>
          )}
        </div>

        <section className="surface xl:sticky xl:top-5" aria-label="Model and run">
          <div className="p-5">
            <h2 className="mb-3 font-serif text-lg font-semibold text-ink">Model</h2>
            {anyModel ? (
              <>
                {mode === 'upload' && (
                  <label className="mb-3 flex cursor-pointer items-start gap-2.5 text-sm text-soft">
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
                {!auto && <ModelSelect models={models.models} value={model} onChange={setModel} imagery={sample?.domain} />}
                {!auto && !sample && (
                  <p className="mt-2.5 text-xs text-muted">
                    LEVIR-CD models expect 0.5 m aerial imagery; Sentinel-2 models expect 10 m Sentinel-2 true colour.
                    A mismatch is flagged on the result page.
                  </p>
                )}
              </>
            ) : (
              <ErrorBanner error="No model has a trained checkpoint. Train one with `python -m ml.train` first." title="No model available" />
            )}
            <div className="mt-5">
              {auto ? <p className="text-xs text-muted">Decision threshold: the chosen model&apos;s own value. Adjust it afterwards on the results page.</p> : (
                <Field label={`Change probability ≥ ${threshold.toFixed(2)}`} htmlFor="threshold"
                  hint="Starts at the model's validated value. Adjustable on the results page.">
                  <input id="threshold" type="range" min={0.05} max={0.95} step={0.05} value={threshold}
                    onChange={(e) => setThreshold(Number(e.target.value))} className="w-full accent-forest" />
                </Field>
              )}
            </div>
          </div>
          {/* stays in view on short screens, while the settings above it scroll */}
          <div className="sticky bottom-0 z-10 rounded-b-xl border-t border-rule bg-[color-mix(in_srgb,var(--color-sage)_50%,var(--color-paper))] px-5 py-4">
            {submitError && <div className="mb-4"><ErrorBanner error={submitError} title="The analysis could not be started" /></div>}
            <p className="mb-3 text-xs leading-relaxed text-soft" aria-live="polite">
              {!ready
                ? mode === 'upload' ? 'Select a T1 and a T2 image to continue.' : 'Select a sample to continue.'
                : `${sample ? `${DOMAIN_SHORT[sample.domain] ?? sample.domain} pair` : 'Uploaded pair'} · ${auto ? 'model chosen automatically' : modelLabel(model)}`}
            </p>
            <Button variant="primary" className="w-full py-3" disabled={!ready} loading={submitting} onClick={submit}>
              <Play className="h-4 w-4" aria-hidden /> Run change detection
            </Button>
          </div>
        </section>
        </div>
      </div>
      )}
    </>
  )
}

/** The chosen pair at full size, with what is known about it. */
function SampleStage({ sample }: { sample: Sample }) {
  const facts: [string, string][] = [
    ['Source', sample.dataset ?? DOMAIN_SHORT[sample.domain] ?? sample.domain],
    ['Resolution', sample.resolution_note ?? 'not stated'],
    ['Location', sample.georeferenced ? 'georeferenced' : 'no coordinates'],
    ['Ground truth', sample.has_ground_truth ? 'included' : 'none'],
  ]
  return (
    <>
      <PairStage
        before={{ src: sampleUrl(sample.id, 't1'), alt: 'Earlier image', label: 'T1 · before', detail: sample.t1_date ? day(sample.t1_date) : undefined }}
        after={{ src: sampleUrl(sample.id, 't2'), alt: 'Later image', label: 'T2 · after', detail: sample.t2_date ? day(sample.t2_date) : undefined }}
      />
      <dl className="mt-4 grid grid-cols-2 gap-x-5 gap-y-3 lg:grid-cols-4">
        {facts.map(([k, v]) => <div key={k}><dt className="eyebrow">{k}</dt><dd className="mt-1 text-sm text-ink">{v}</dd></div>)}
      </dl>
      <p className="mt-3 text-xs leading-relaxed text-muted">{sample.description}</p>
      {(sample.attribution || sample.license) && (
        <p className="mt-1 text-xs leading-relaxed text-subtle">{[sample.attribution, sample.license && `Licence: ${sample.license}`].filter(Boolean).join(' ')}</p>
      )}
    </>
  )
}

function SampleCard({ sample, selected, onSelect }: { sample: Sample; selected: boolean; onSelect: () => void }) {
  return (
    <button type="button" onClick={onSelect} aria-pressed={selected}
      className={cx('group flex items-center gap-3.5 rounded-xl border p-2.5 text-left transition-colors',
        selected ? 'border-forest bg-sage' : 'border-rule-strong bg-paper hover:border-forest')}>
      <span className="grid shrink-0 grid-cols-2 gap-0.5 overflow-hidden rounded-md bg-well">
        <SettledImage src={sampleUrl(sample.id, 't1')} alt="" className="h-16 w-14 object-cover" />
        <SettledImage src={sampleUrl(sample.id, 't2')} alt="" className="h-16 w-14 object-cover" />
      </span>
      <span className="min-w-0">
        <span className="block text-sm font-medium leading-snug text-ink">{sample.name}</span>
        <span className="mt-1.5 flex flex-wrap gap-1.5">
          <Tag>{DOMAIN_SHORT[sample.domain] ?? sample.domain}</Tag>
          {sample.has_ground_truth && <Tag tone="accent">ground truth</Tag>}
          {sample.georeferenced && <Tag tone="accent">georeferenced</Tag>}
        </span>
      </span>
    </button>
  )
}
