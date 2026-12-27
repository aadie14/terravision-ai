import L from 'leaflet'
import { LocateFixed } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { GeoJSON as GeoJsonLayer, ImageOverlay, MapContainer, Rectangle, ScaleControl, TileLayer, useMap, useMapEvents } from 'react-leaflet'

import { prefersReducedMotion } from '../lib/fresh'
import type { BBox, Bounds } from '../lib/types'
import { cx } from './ui'

const OSM_URL = 'https://tile.openstreetmap.org/{z}/{x}/{y}.png'
const OSM_ATTRIBUTION = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'

function toLatLngBounds(b: Bounds | BBox): L.LatLngBoundsExpression {
  return [
    [b.south, b.west],
    [b.north, b.east],
  ]
}

/** Click-drag rectangle drawing. While `active`, map panning is suspended. */
function RectangleDrawer({ active, onDrawn }: { active: boolean; onDrawn: (bbox: BBox) => void }) {
  const map = useMap()
  const start = useRef<L.LatLng | null>(null)
  const rubber = useRef<L.Rectangle | null>(null)

  useEffect(() => {
    const container = map.getContainer()
    if (active) {
      map.dragging.disable()
      container.classList.add('drawing')
    } else {
      map.dragging.enable()
      container.classList.remove('drawing')
    }
    return () => {
      map.dragging.enable()
      container.classList.remove('drawing')
    }
  }, [active, map])

  useMapEvents({
    mousedown(e) {
      if (!active) return
      start.current = e.latlng
      rubber.current = L.rectangle(L.latLngBounds(e.latlng, e.latlng), { color: '#344b3d', weight: 2, dashArray: '6 4' }).addTo(map)
    },
    mousemove(e) {
      if (!active || !start.current || !rubber.current) return
      rubber.current.setBounds(L.latLngBounds(start.current, e.latlng))
    },
    mouseup(e) {
      if (!active || !start.current) return
      const bounds = L.latLngBounds(start.current, e.latlng)
      rubber.current?.remove()
      rubber.current = null
      start.current = null
      if (bounds.getNorth() - bounds.getSouth() < 1e-5 || bounds.getEast() - bounds.getWest() < 1e-5) return
      onDrawn({ west: bounds.getWest(), south: bounds.getSouth(), east: bounds.getEast(), north: bounds.getNorth() })
    },
  })
  return null
}

/** Leaflet focuses the map on mouse down. The page scrolls inside <main>, which Leaflet does not restore, so the page
 *  jumped in the middle of a drag and distorted the drawn area. */
function FocusWithoutScroll() {
  const map = useMap()
  useEffect(() => {
    const container = map.getContainer()
    container.focus = () => HTMLElement.prototype.focus.call(container, { preventScroll: true })
  }, [map])
  return null
}

function FlyTo({ target }: { target: Bounds | BBox | null }) {
  const map = useMap()
  useEffect(() => {
    if (target) map.fitBounds(toLatLngBounds(target), { padding: [24, 24], maxZoom: 15 })
  }, [target, map])
  return null
}

/** Returns to the place the map was opened on. */
function FitButton({ target }: { target: Bounds | BBox }) {
  const map = useMap()
  const button = useRef<HTMLButtonElement>(null)
  useEffect(() => { if (button.current) L.DomEvent.disableClickPropagation(button.current) }, [])
  return (
    <button ref={button} type="button" aria-label="Fit the map to the area" title="Fit to area"
      onClick={() => map.fitBounds(toLatLngBounds(target), { padding: [24, 24], maxZoom: 15 })}
      className="map-chip absolute left-3 top-[5.4rem] z-[900] flex h-8 w-8 items-center justify-center hover:!bg-sage">
      <LocateFixed className="h-4 w-4" aria-hidden />
    </button>
  )
}

/** Coordinates under the pointer, written straight to the page so that moving the mouse renders nothing. */
function CoordinateReadout() {
  const out = useRef<HTMLDivElement>(null)
  useMapEvents({
    mousemove(e) {
      if (!out.current) return
      const { lat, lng } = e.latlng
      out.current.textContent = `${Math.abs(lat).toFixed(4)}° ${lat < 0 ? 'S' : 'N'}  ${Math.abs(lng).toFixed(4)}° ${lng < 0 ? 'W' : 'E'}`
      out.current.hidden = false
    },
    mouseout() { if (out.current) out.current.hidden = true },
  })
  return <div ref={out} hidden aria-hidden className="map-chip tabular pointer-events-none absolute bottom-10 left-3 z-[900] whitespace-pre px-2 py-1 text-[11px]" />
}

export interface LegendItem { label: string; color?: string; kind: 'fill' | 'line' | 'box' | 'image' }

function MapLegend({ items }: { items: LegendItem[] }) {
  return (
    <ul aria-label="Map legend" className="map-chip pointer-events-none absolute right-3 top-3 z-[900] space-y-1 px-3 py-2 text-xs">
      {items.map((item) => (
        <li key={item.label} className="flex items-center gap-2">
          <span aria-hidden className={item.kind === 'line' ? 'w-3.5 border-t-2' : cx('h-2.5 w-3.5 rounded-[1px]', item.kind === 'box' && 'border-2')}
            style={item.kind === 'line' || item.kind === 'box' ? { borderColor: item.color } : { background: item.kind === 'image' ? 'linear-gradient(135deg, #3d4a35, #a08c6c)' : item.color }} />
          {item.label}
        </li>
      ))}
    </ul>
  )
}

const MAX_DRAWN = 400 // beyond this many outlines, fading is cheaper and reads the same

/** Outlines draw themselves around each region. pathLength makes one dash cover any outline, whatever the zoom. */
function drawRegions(layer: L.GeoJSON) {
  const regions = layer.getLayers()
  for (const region of regions) {
    const path = region instanceof L.Path ? region.getElement() : null
    path?.setAttribute('pathLength', '1')
    path?.classList.add(regions.length > MAX_DRAWN ? 'boundary-line' : 'region-line')
  }
}

const versions = new WeakMap<object, number>()
let lastVersion = 0

/** One number per collection object. A Leaflet GeoJSON layer never looks at its data again after it was created, so
 *  new data needs a new layer, and nothing inside the data (such as how many regions it has) tells reliably that it is new. */
function versionOf(data: object): number {
  let version = versions.get(data)
  if (!version) versions.set(data, version = ++lastVersion)
  return version
}

// constant, because react-leaflet restyles every outline whenever it is handed a new style object
const REGION_STYLE = { color: '#fff3d6', weight: 1, opacity: 0.9, fillOpacity: 0 }

const BOUNDARY = '#3a5f78'
const AREA = '#242a26'

export interface OverlayLayer {
  key: string
  url: string
  bounds: Bounds
  opacity: number
  /** Uncover this layer from top to bottom, once per name and visit: neither a new threshold nor reopening the map replays it. */
  reveal?: string
}

/** Reveals already shown. Outlives the map, which is rebuilt each time its tab is opened. */
const played = new Set<string>()

/** Leaflet map with an optional AOI rectangle, drawing mode and georeferenced image overlays. */
export function GeoMap({ aoi, drawing = false, onDrawn, focus, overlays = [], height = 'clamp(23rem, 58vh, 44rem)', boundary, boundaryLabel = 'Boundary', polygons, polygonsReveal = 'regions', legend = [] }: {
  boundaryLabel?: string
  /** Entries for the overlays; the boundary and the selected area add their own. */
  legend?: LegendItem[]
  boundary?: GeoJSON.FeatureCollection | null
  /** Drawn again whenever this is another object, so pass the same one while nothing has changed */
  polygons?: GeoJSON.FeatureCollection | null
  /** Like `reveal` of a layer: the outlines draw themselves once per name */
  polygonsReveal?: string
  aoi?: BBox | null
  drawing?: boolean
  onDrawn?: (bbox: BBox) => void
  focus?: Bounds | BBox | null
  overlays?: OverlayLayer[]
  height?: number | string
}) {
  const [motion] = useState(() => !prefersReducedMotion())
  const [offline, setOffline] = useState(false)
  const items: LegendItem[] = [
    ...legend,
    ...(aoi ? [{ label: 'Selected area', color: AREA, kind: 'box' as const }] : []),
    ...(boundary?.features.length ? [{ label: boundaryLabel, color: BOUNDARY, kind: 'line' as const }] : []),
  ]
  return (
    <MapContainer
      zoomSnap={0.5}
      zoomAnimation={motion}
      fadeAnimation={motion}
      markerZoomAnimation={motion}
      inertia={motion}
      center={[22.6, 80.0]}
      zoom={5}
      minZoom={4}
      maxBounds={[[4, 62], [39, 102]]}
      maxBoundsViscosity={0.8}
      scrollWheelZoom
      style={{ height, width: '100%' }}
    >
      <TileLayer url={OSM_URL} attribution={OSM_ATTRIBUTION} maxZoom={19} className="basemap"
        eventHandlers={{ tileerror: () => setOffline(true), tileload: () => setOffline(false) }} />
      {overlays.map((layer) => (
        <ImageOverlay key={layer.key} url={layer.url} bounds={toLatLngBounds(layer.bounds)} opacity={layer.opacity} className="pixelated"
          eventHandlers={{
            load: (e) => {
              if (!layer.reveal || played.has(layer.reveal)) return
              played.add(layer.reveal)
              ;(e.target as L.ImageOverlay).getElement()?.classList.add('layer-wipe')
            },
          }} />
      ))}
      {boundary && boundary.features.length > 0 && (
        <GeoJsonLayer key={`b-${boundary.features.length}-${JSON.stringify(boundary.features[0]?.properties)}`} data={boundary}
          interactive={false} style={{ color: BOUNDARY, weight: 1.4, fillOpacity: 0, className: 'boundary-line' }} />
      )}
      {polygons && polygons.features.length > 0 && (
        <GeoJsonLayer key={`p-${versionOf(polygons)}`} data={polygons} interactive={false}
          eventHandlers={{ add: (e) => { if (!played.has(polygonsReveal)) drawRegions(e.target as L.GeoJSON); played.add(polygonsReveal) } }}
          style={REGION_STYLE} />
      )}
      {aoi && <Rectangle bounds={toLatLngBounds(aoi)} pathOptions={{ color: AREA, weight: 3, fillColor: '#fbfaf6', fillOpacity: 0.25 }} />}
      {onDrawn && <RectangleDrawer active={drawing} onDrawn={onDrawn} />}
      <ScaleControl position="bottomleft" imperial={false} />
      <CoordinateReadout />
      {items.length > 0 && <MapLegend items={items} />}
      <div className="map-chip pointer-events-none absolute bottom-7 left-1/2 z-[900] hidden -translate-x-1/2 px-1.5 py-1 sm:block" title="North is up">
        <svg viewBox="0 0 20 30" className="h-7 w-5" role="img" aria-label="North is up"><path d="M10 11L15 28L10 24Z" fill="var(--color-forest)" /><path d="M10 11L5 28L10 24Z" fill="none" stroke="var(--color-forest)" /><text x="10" y="8" textAnchor="middle" fontSize="9" fontWeight="700" fill="var(--color-ink)">N</text></svg>
      </div>
      {focus && <FitButton target={focus} />}
      {offline && (
        <div role="status" className="map-chip pointer-events-none absolute bottom-7 right-3 z-[900] max-w-[60%] px-2.5 py-1.5 text-xs">
          Background map unavailable offline. Imagery and boundaries still work.
        </div>
      )}
      <FocusWithoutScroll />
      <FlyTo target={focus ?? null} />
    </MapContainer>
  )
}

/** Approximate box size in km (equirectangular; good enough for an on-screen readout). */
// eslint-disable-next-line react-refresh/only-export-components
export function bboxSizeKm(b: BBox): { width: number; height: number } {
  const midLat = ((b.south + b.north) / 2) * (Math.PI / 180)
  return { width: (b.east - b.west) * 111.32 * Math.cos(midLat), height: (b.north - b.south) * 110.574 }
}
