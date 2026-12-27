/** India drawn from the bundled state boundaries, so it works without internet. */
export function IndiaMap({ shapes, highlighted }: { shapes: GeoJSON.FeatureCollection; highlighted: string[] }) {
  const lon0 = 67.5, lon1 = 98, lat0 = 6, lat1 = 37.5
  const k = 20
  const x = (lon: number) => ((lon - lon0) * k * Math.cos((22 * Math.PI) / 180)).toFixed(1)
  const y = (lat: number) => ((lat1 - lat) * k).toFixed(1)
  const path = (geometry: GeoJSON.Geometry) => {
    const polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.type === 'MultiPolygon' ? geometry.coordinates : []
    return polygons.flatMap((rings) => rings.map((ring) => `M${ring.map(([lon, lat]) => `${x(lon)} ${y(lat)}`).join('L')}Z`)).join('')
  }
  return (
    <svg viewBox={`0 0 ${x(lon1)} ${y(lat0)}`} className="mx-auto h-auto max-h-[430px] w-full" role="img"
      aria-label={highlighted.length ? `Map of India with analysed states: ${highlighted.join(', ')}` : 'Map of India'}>
      {shapes.features.map((f, i) => {
        const on = highlighted.includes(String(f.properties?.name))
        return (
          <path key={i} className="state-shape" data-on={on || undefined} d={path(f.geometry)} fill={on ? 'var(--color-forest)' : 'var(--color-sage)'} stroke={on ? 'var(--color-paper)' : '#8f9a8d'} strokeWidth={on ? 1.6 : 0.8}>
            <title>{String(f.properties?.name)}{on ? ' · analysed' : ''}</title>
          </path>
        )
      })}
    </svg>
  )
}
