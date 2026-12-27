import { expect, test } from '@playwright/test'
import type { Page } from '@playwright/test'

// Motion layer: pointer effects, one-time entrances, and their absence on touch screens and with reduced motion.
// Reads whatever is stored; starts no analysis. Every test stands alone, so the file can run in parallel.
test.describe.configure({ mode: 'parallel' })

const light = (page: Page) => page.getByTestId('contour-field').evaluate((el) => ({
  x: Number.parseFloat(el.style.getPropertyValue('--field-x')), y: Number.parseFloat(el.style.getPropertyValue('--field-y')),
  on: Number.parseFloat(el.style.getPropertyValue('--field-on') || '0'), top: el.getBoundingClientRect().top,
}))
/** Counts how often the contour canvas is redrawn during `ms`. */
const redraws = (page: Page, ms: number) => page.evaluate(async (wait) => {
  const proto = CanvasRenderingContext2D.prototype
  const original = proto.clearRect
  let n = 0
  proto.clearRect = function (...args) { n += 1; return original.apply(this, args) }
  await new Promise((done) => setTimeout(done, wait))
  proto.clearRect = original
  return n
}, ms)

test('the light follows the pointer, eases, and steps back over imagery', async ({ page }) => {
  await page.goto('/research')
  await expect(page.getByRole('heading', { name: 'Research & model information' })).toBeVisible()
  await page.mouse.move(1000, 200)
  await expect.poll(async () => (await light(page)).on).toBeGreaterThan(0.95)
  await page.mouse.move(400, 500)
  const early = await light(page)
  expect(early.x).toBeGreaterThan(400) // still on its way
  await expect.poll(async () => Math.round((await light(page)).x)).toBeCloseTo(400, -1)
  const settled = await light(page)
  expect(settled.y + settled.top).toBeCloseTo(500, -1)

  await page.goto('/new?source=sample')
  const image = page.getByAltText('Later image')
  await expect(image).toBeVisible()
  await page.mouse.move(700, 100)
  await image.hover()
  await expect.poll(async () => (await light(page)).on).toBeLessThan(0.05)
})

test('image cards tilt with the pointer and return, buttons carry the light', async ({ page }) => {
  await page.goto('/new?source=sample')
  const card = page.locator('.tilt').first()
  await card.scrollIntoViewIfNeeded()
  const box = (await card.boundingBox())!
  const transform = () => card.evaluate((el) => getComputedStyle(el).transform)
  await page.mouse.move(box.x + box.width * 0.9, box.y + box.height * 0.2, { steps: 4 })
  await expect.poll(transform).toContain('matrix3d')
  await page.mouse.move(5, 5)
  await expect.poll(transform).toBe('none')
  const run = page.getByRole('button', { name: /run change detection/i })
  await run.hover({ position: { x: 20, y: 10 } })
  await expect.poll(() => run.evaluate((el) => Number.parseFloat(el.style.getPropertyValue('--gx')))).toBeLessThan(12)
})

test('counters end on the stored figure and bars reach their value', async ({ page, request }) => {
  const stats = await (await request.get('/api/analyses/stats')).json()
  await page.goto('/')
  await expect(page.getByTestId('stat-Total analyses')).toHaveText(stats.total.toLocaleString('en-US'))
  const bar = page.locator('.meter > span').first()
  await bar.evaluate((el) => el.scrollIntoView({ block: 'center' })) // no size to wait for until it has played
  await expect(page.locator('[data-reveal="play"] .meter > span').first()).toBeAttached()
  const width = () => bar.evaluate((el) => el.getBoundingClientRect().width / el.parentElement!.getBoundingClientRect().width)
  const share = await bar.evaluate((el) => Number.parseFloat(el.style.transform.slice(7)))
  await expect.poll(width).toBeCloseTo(share, 2)
})

test('pipeline stages and the second chart wait until they are scrolled into view', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 700 })
  await page.goto('/research')
  const stages = page.locator('.stage')
  await expect(stages).toHaveCount(6)
  await expect(stages.nth(5)).toHaveAttribute('data-reveal', 'wait')
  for (let i = 0; i < 6; i++) {
    await stages.nth(i).scrollIntoViewIfNeeded()
    await page.locator('main').evaluate((m) => m.scrollBy(0, 200))
    await expect(stages.nth(i)).toHaveAttribute('data-reveal', 'play')
    await expect(stages.nth(i).locator('h3')).toHaveCSS('opacity', '1')
  }
  await page.setViewportSize({ width: 1440, height: 900 })
  await page.goto('/compare')
  const chart = page.locator('#bench-OSCD [data-reveal]').first()
  await expect(chart).toHaveAttribute('data-reveal', 'wait')
  await page.getByRole('button', { name: 'OSCD', exact: true }).click()
  await expect(chart).toHaveAttribute('data-reveal', 'play')
})

test('the section stays marked in the navigation on each of its pages', async ({ page }) => {
  for (const path of ['/compare', '/research']) {
    await page.goto(path)
    await expect(page.getByRole('link', { name: 'Model Information' })).toHaveAttribute('aria-current', 'page')
  }
})

test('the change layer is uncovered on the first opening of the map only', async ({ page, request }) => {
  const { items } = await (await request.get('/api/analyses?limit=100&status=completed')).json()
  const item = items.find((a: { georeferenced: boolean }) => a.georeferenced)
  test.skip(!item, 'needs a stored georeferenced analysis')
  await page.goto(`/results/${item.id}`)
  const layers = page.locator('.leaflet-image-layer')
  await page.getByRole('tab', { name: 'Map' }).click()
  await expect(layers).toHaveCount(2)
  await expect(layers.nth(1)).toHaveClass(/layer-wipe/)
  await page.waitForTimeout(1200)
  await expect(layers.nth(1)).toHaveCSS('clip-path', 'none') // nothing stays covered
  await page.getByRole('tab', { name: 'Overlay', exact: true }).click()
  await page.getByRole('tab', { name: 'Map' }).click()
  await expect(layers).toHaveCount(2)
  await page.waitForTimeout(500)
  await expect(page.locator('.layer-wipe, .region-line')).toHaveCount(0)
})

test('a threshold change moves the outlines on the map even when the number of regions stays the same', async ({ page, request }) => {
  const { items } = await (await request.get('/api/analyses?limit=100&status=completed')).json()
  const item = items.find((a: { georeferenced: boolean }) => a.georeferenced)
  test.skip(!item, 'needs a stored georeferenced analysis')
  // canned answers: the stored analysis is only read, never re-thresholded
  const stored = await (await request.get(`/api/analyses/${item.id}/results`)).json()
  const b = stored.results.geospatial.map_overlay_bounds
  let shift = 0.2
  const box = (at: number) => {
    const x = b.west + (b.east - b.west) * at, y = b.south + (b.north - b.south) * at, w = (b.east - b.west) / 10
    return { type: 'Feature', properties: {}, geometry: { type: 'Polygon', coordinates: [[[x, y], [x + w, y], [x + w, y + w], [x, y + w], [x, y]]] } }
  }
  let served = 0
  await page.route('**/downloads/regions_geojson*', (route) => {
    served += 1
    return route.fulfill({ json: { type: 'FeatureCollection', features: [box(shift), box(shift + 0.3)] } })
  })
  await page.route('**/threshold', (route) => route.fulfill({ json: { ...stored, results: { ...stored.results, threshold: route.request().postDataJSON().threshold } } }))

  await page.goto(`/results/${item.id}`)
  await page.getByRole('tab', { name: 'Map' }).click()
  const outlines = page.locator('.leaflet-overlay-pane path[stroke="#fff3d6"]')
  await expect(outlines).toHaveCount(2)
  await page.waitForTimeout(1000) // the map has settled on the area
  const shapes = () => outlines.evaluateAll((all) => all.map((el) => el.getAttribute('d')))
  const first = await shapes()

  shift = 0.4
  await page.locator('#res-threshold').fill('0.61')
  await expect.poll(shapes).not.toEqual(first)
  await expect(outlines).toHaveCount(2)
  await expect(page.locator('.region-line')).toHaveCount(0) // updated in place, without replaying the entrance

  // the same regions again: the very same elements stay on the map
  await outlines.evaluateAll((all) => all.forEach((el) => el.setAttribute('data-kept', '')))
  const before = served
  await page.locator('#res-threshold').fill('0.62')
  await expect.poll(() => served).toBeGreaterThan(before)
  await page.waitForTimeout(500)
  await expect(page.locator('path[data-kept]')).toHaveCount(2)
})

test('reduced motion: nothing follows, nothing waits, nothing is redrawn', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/research')
  await expect(page.locator('.stage')).toHaveCount(6)
  await expect(page.locator('[data-reveal]')).toHaveCount(0)
  await page.mouse.move(900, 300, { steps: 5 })
  expect(await redraws(page, 600)).toBe(0)
  expect((await light(page)).on).toBe(0)
  await page.goto('/new?source=sample')
  await page.locator('.tilt').first().hover()
  await expect(page.locator('[data-tilting]')).toHaveCount(0)
  // switching the preference off brings the field to life without a reload
  await page.emulateMedia({ reducedMotion: 'no-preference' })
  expect(await redraws(page, 600)).toBeGreaterThan(2)
})

test('touch screens get a still background', async ({ browser, baseURL }) => {
  const context = await browser.newContext({ baseURL, hasTouch: true, isMobile: true, viewport: { width: 390, height: 844 } })
  const page = await context.newPage()
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'How far to trust it' })).toBeVisible()
  await page.touchscreen.tap(200, 300)
  expect(await redraws(page, 600)).toBe(0)
  await context.close()
})

test('comparison views blend and quick changes always end on the last choice', async ({ page, request }) => {
  const { items } = await (await request.get('/api/analyses?limit=50&status=completed')).json()
  test.skip(!items.length, 'needs a stored analysis')
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await page.goto(`/results/${items[0].id}`)
  await page.evaluate(() => {
    const w = window as unknown as { blends: number }, start = document.startViewTransition.bind(document)
    w.blends = 0
    document.startViewTransition = ((update: () => void) => { w.blends += 1; return start(update) }) as typeof document.startViewTransition
  })
  for (const name of ['Overlay', 'Change mask', 'Confidence', 'Side by side']) await page.getByRole('tab', { name }).click()
  await expect(page.getByRole('tab', { name: 'Side by side' })).toHaveAttribute('aria-selected', 'true')
  await expect(page.getByText('The same ground on both dates.')).toBeVisible()
  expect(await page.evaluate(() => (window as unknown as { blends: number }).blends)).toBe(4)
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.getByRole('tab', { name: 'Overlay' }).click()
  await expect(page.getByText('Predicted change on the later image.')).toBeVisible()
  expect(await page.evaluate(() => (window as unknown as { blends: number }).blends)).toBe(4)
  expect(errors).toEqual([])
})

test('the architecture drawing is complete with reduced motion and gives way to small drawings on a phone', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/research')
  const drawing = page.getByRole('img', { name: /^Architecture: two images/ })
  await expect(drawing).toBeVisible()
  expect(await drawing.locator('.wire').evaluateAll((all) => all.every((el) => getComputedStyle(el).strokeDasharray === 'none'))).toBe(true)
  expect(await drawing.locator('.pulse').evaluateAll((all) => all.every((el) => getComputedStyle(el).opacity === '0'))).toBe(true)
  await page.setViewportSize({ width: 390, height: 844 })
  await expect(drawing).toBeHidden()
  await expect(page.locator('.stage svg:visible')).toHaveCount(6)
})
