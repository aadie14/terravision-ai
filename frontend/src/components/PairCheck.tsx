import { api } from '../lib/api'
import { toApiError, useAsync } from '../lib/hooks'
import { Card, ErrorBanner, KeyValue, Spinner, WarningList } from './ui'

/** Validates the chosen pair and shows its geographic metadata before any model runs. */
export function PairCheck({ t1, t2 }: { t1: File; t2: File }) {
  const { data, error, loading } = useAsync(() => api.inspectPair(t1, t2), [t1, t2])
  if (loading) return <Card title="Image check"><Spinner label="Checking the images…" /></Card>
  if (error) return <ErrorBanner error={toApiError(error)} title="These images cannot be analysed" />
  if (!data) return null
  const found = data.location
  return (
    <Card title="Image check" subtitle="Compatible pair">
      {data.previews && (
        <div className="mb-4 grid grid-cols-2 gap-3">
          <img src={data.previews.t1} alt="Before preview" className="w-full rounded-xl border border-ink-700" />
          <img src={data.previews.t2} alt="After preview" className="w-full rounded-xl border border-ink-700" />
        </div>
      )}
      <KeyValue rows={[
        ['Size', `${data.width} × ${data.height} px`],
        ['Georeferencing', data.georeferenced ? `${data.crs} · pixel ${data.resolution?.map((v) => +v.toPrecision(3)).join(' × ')}` : 'none: location and map are unavailable'],
        ...(found ? [
          ['State / UT', found.states.map((s) => s.name).join(', ')] as [string, string],
          ['District', found.districts.map((d) => `${d.name} (${d.percent.toFixed(0)}%)`).join(', ')] as [string, string],
          ['Centre', `${found.centre.lat.toFixed(5)}° N, ${found.centre.lon.toFixed(5)}° E`] as [string, string],
        ] : []),
      ]} />
      {data.warnings.length > 0 && <div className="mt-3"><WarningList warnings={data.warnings} /></div>}
    </Card>
  )
}
