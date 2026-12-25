import { api } from '../lib/api'
import { useAsync } from '../lib/hooks'
import { Card } from './ui'

export interface LocationValue { state: string; district: string; place: string; pixelSize: string }
export const NO_LOCATION: LocationValue = { state: '', district: '', place: '', pixelSize: '' }

const input = 'w-full rounded-lg border border-ink-600 bg-ink-900 px-3 py-2 text-sm text-ink-100'

export function LocationFields({ value, onChange }: { value: LocationValue; onChange: (v: LocationValue) => void }) {
  const regions = useAsync(() => api.regions(), [])
  const districts = useAsync(() => (value.state ? api.districts(value.state) : Promise.resolve(null)), [value.state])
  const names = (districts.data?.features ?? []).map((f) => String(f.properties?.name)).sort()
  return (
    <Card title="Declared location (optional)" subtitle="GeoTIFF locations are identified from the image; use this only for images without coordinates">
      <div className="grid gap-3 md:grid-cols-2">
        <select aria-label="State or Union Territory" className={input} value={value.state}
          onChange={(e) => onChange({ ...value, state: e.target.value, district: '' })}>
          <option value="">State / Union Territory</option>
          {(regions.data?.regions ?? []).map((r) => <option key={r.name} value={r.name}>{r.name}</option>)}
        </select>
        <select aria-label="District" className={input} value={value.district} disabled={!names.length}
          onChange={(e) => onChange({ ...value, district: e.target.value })}>
          <option value="">District (Census 2011)</option>
          {names.map((n) => <option key={n} value={n}>{n}</option>)}
        </select>
        <input aria-label="Place name" className={input} maxLength={120} placeholder="Place name (optional)"
          value={value.place} onChange={(e) => onChange({ ...value, place: e.target.value })} />
        <input aria-label="Pixel size in metres" className={input} type="number" min="0.1" max="1000" step="0.1"
          placeholder="Pixel size in m (PNG/JPEG only)" value={value.pixelSize}
          onChange={(e) => onChange({ ...value, pixelSize: e.target.value })} />
      </div>
      <p className="mt-3 text-xs text-ink-400">
        GeoTIFFs are checked against the selected state and measured from their own coordinates. For PNG or JPEG the
        location is recorded as you declare it, and area is estimated only if you give the pixel size.
      </p>
    </Card>
  )
}
