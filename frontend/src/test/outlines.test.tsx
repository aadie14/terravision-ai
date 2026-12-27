import { fireEvent, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { beforeEach, expect, it, vi } from 'vitest'

import { fixtures, mockApi, renderApp } from './helpers'

const drawn = vi.hoisted(() => ({ outlines: 0 }))

// jsdom cannot draw a Leaflet map. This stand-in keeps the one behaviour that matters here: like the real react-leaflet
// layer, GeoJSON reads its data when it is created and ignores the prop afterwards.
vi.mock('react-leaflet', () => {
  const Nothing = () => null
  return {
    MapContainer: ({ children }: { children: React.ReactNode }) => <div>{children}</div>,
    GeoJSON: ({ data }: { data: GeoJSON.FeatureCollection }) => {
      const [created] = useState(() => { drawn.outlines += 1; return data })
      return <output data-testid="outlines">{created.features.map((f) => (f.geometry as GeoJSON.Polygon).coordinates[0][0][0]).join(' ')}</output>
    },
    ImageOverlay: Nothing, Rectangle: Nothing, ScaleControl: Nothing, TileLayer: Nothing,
    useMap: () => ({ getContainer: () => document.createElement('div'), dragging: { enable: Nothing, disable: Nothing }, fitBounds: Nothing }),
    useMapEvents: Nothing,
  }
})

const id = 'a'.repeat(32)
const regions = (...lons: number[]) => ({
  type: 'FeatureCollection',
  features: lons.map((x, i) => ({ type: 'Feature', properties: { region_id: i + 1 }, geometry: { type: 'Polygon', coordinates: [[[x, 13], [x + 0.01, 13], [x + 0.01, 13.01], [x, 13]]] } })),
})
const bounds = { west: 77, south: 13, east: 78, north: 14 }
const geospatial = {
  crs: 'EPSG:32643', crs_is_projected: true, crs_units: 'metre', bounds: [0, 0, 1, 1], bounds_wgs84: bounds, map_overlay_bounds: bounds, resolution: [10, 10],
  region_count: 2, changed_area_m2: 90000, changed_area_ha: 9, area_method: 'geodesic', regions_truncated: false, footprint_area_m2: 1e6, footprint_area_km2: 1,
}
const analysis = fixtures.analysis({ georeferenced: true, artifacts: ['t1', 't2', 'mask', 'regions_geojson'] })
const result = (threshold: number) => ({ analysis, results: fixtures.results({ georeferenced: true, geospatial, threshold }), downloads: {} })

let outlines: () => { status?: number; body: unknown }

async function openMap() {
  const { calls } = mockApi({
    'GET /health': { body: fixtures.health }, 'GET /api/system': { body: fixtures.system }, 'GET /api/models': { body: fixtures.models },
    'GET /api/regions': { body: { type: 'FeatureCollection', features: [] } },
    [`GET /api/analyses/${id}/downloads/regions_geojson`]: () => outlines(),
    [`POST /api/analyses/${id}/threshold`]: (init) => ({ body: result(JSON.parse(init!.body as string).threshold) }),
    [`GET /api/analyses/${id}/results`]: { body: result(0.5) },
    [`GET /api/analyses/${id}`]: { body: analysis },
  })
  renderApp(`/results/${id}`)
  await userEvent.click(await screen.findByRole('tab', { name: 'Map' }))
  await waitFor(() => expect(screen.getByTestId('outlines')).toHaveTextContent('77.1 77.2'))
  return () => calls.filter((c) => c.url.includes('regions_geojson')).length
}
const setThreshold = (value: string) => fireEvent.change(screen.getByLabelText(/^Threshold/), { target: { value } })

beforeEach(() => {
  drawn.outlines = 0
  outlines = () => ({ body: regions(77.1, 77.2) })
})

it('redraws the outlines when a threshold moves the regions but leaves their number unchanged', async () => {
  await openMap()
  outlines = () => ({ body: regions(77.3, 77.4) })
  setThreshold('0.7')
  await waitFor(() => expect(screen.getByTestId('outlines')).toHaveTextContent('77.3 77.4'), { timeout: 3000 })
  expect(drawn.outlines).toBe(2)
})

it('keeps the drawn outlines when the new threshold gives the same regions', async () => {
  const fetched = await openMap()
  setThreshold('0.51')
  await waitFor(() => expect(fetched()).toBe(2), { timeout: 3000 })
  await new Promise((done) => setTimeout(done, 50))
  expect(drawn.outlines).toBe(1)
})

it('removes the outlines instead of showing old ones when the new ones cannot be loaded', async () => {
  await openMap()
  outlines = () => { throw new TypeError('network down') }
  setThreshold('0.7')
  await waitFor(() => expect(screen.queryByTestId('outlines')).not.toBeInTheDocument(), { timeout: 3000 })
})
