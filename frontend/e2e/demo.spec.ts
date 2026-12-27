import { expect, test } from '@playwright/test'
import path from 'node:path'

// Integration: frontend -> API -> real model inference -> results, following the demo script.
// Screenshots go to test-results/ (ignored by git). To refresh the committed evidence on purpose, set
// TV_SHOTS_DIR to ../evidence/screenshots.
const shots = path.resolve(process.env.TV_SHOTS_DIR ?? path.resolve(import.meta.dirname, '../test-results/screenshots'))
const shot = (name: string) => path.join(shots, `${name}.png`)
const samples = path.resolve(import.meta.dirname, '../../samples')

test.describe.configure({ mode: 'serial' })

test('01 backend health and system status', async ({ page, request }) => {
  const health = await request.get('/health')
  expect(health.ok()).toBeTruthy()
  const body = await health.json()
  expect(body.status).toBe('ok')
  expect(body.models_available).toBe(4)
  await page.goto('/settings')
  await expect(page.getByText('Backend health')).toBeVisible()
  await expect(page.getByText(/Device in use/)).toBeVisible()
  await page.screenshot({ path: shot('01_system_status'), fullPage: true })
})

test('02 sample analysis with ground truth: Swin transformer', async ({ page }) => {
  await page.goto('/new')
  await page.getByRole('tab', { name: /bundled samples/i }).click()
  await page.screenshot({ path: shot('02_sample_selection'), fullPage: true })
  await page.getByRole('button', { name: /dense change/i }).click()
  await page.getByRole('radio', { name: /^Siamese Swin Transformer LEVIR-CD/ }).click()
  await page.getByRole('button', { name: /run change detection/i }).click()

  await expect(page).toHaveURL(/\/results\/[0-9a-f]{32}$/)
  await expect(page.getByTestId('stat-F1-score')).toBeVisible({ timeout: 90_000 })
  const f1 = Number.parseFloat((await page.getByTestId('stat-F1-score').innerText()).replace('%', ''))
  const iou = Number.parseFloat((await page.getByTestId('stat-IoU').innerText()).replace('%', ''))
  expect(f1).toBeGreaterThan(50) // a trained model, not random weights
  expect(iou).toBeGreaterThan(40)
  await expect(page.getByTestId('stat-Changed pixels')).toContainText('%')
  await expect(page.getByRole('table', { name: 'Confusion matrix' })).toBeVisible()
  await page.waitForLoadState('networkidle')
  await page.screenshot({ path: shot('03_result_before_after_slider'), fullPage: true })

  for (const [tab, name] of [['Side by side', '04_side_by_side'], ['Overlay', '05_overlay'], ['Change mask', '06_change_mask'],
    ['Confidence', '07_confidence'], ['Ground truth', '08_ground_truth_comparison']] as const) {
    await page.getByRole('tab', { name: tab }).click()
    await page.waitForLoadState('networkidle')
    await page.screenshot({ path: shot(name), fullPage: true })
  }

  // threshold control re-thresholds on the server and the statistics change
  const before = await page.getByTestId('stat-Changed pixels').innerText()
  await page.locator('#res-threshold').fill('0.9')
  await expect(page.getByTestId('stat-Changed pixels')).not.toHaveText(before, { timeout: 15_000 })
  await page.screenshot({ path: shot('09_threshold_adjusted'), fullPage: true })

  // downloads
  for (const label of ['Change mask (PNG)', 'Overlay (PNG)', 'Results (JSON)']) {
    const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('link', { name: label }).click()])
    expect(download.suggestedFilename()).toMatch(/^terravision_[0-9a-f]{8}_/)
  }
  await expect(page.getByRole('link', { name: 'Change mask (GeoTIFF)' })).toHaveCount(0) // not georeferenced

  // CNN vs transformer on the same pair
  await page.getByRole('button', { name: /Re-run with FC-Siam-diff/ }).click()
  await expect(page.getByText('FC-Siam-diff (CNN baseline)').first()).toBeVisible({ timeout: 90_000 })
  await expect(page.getByTestId('stat-F1-score')).toBeVisible({ timeout: 90_000 })
  await page.waitForLoadState('networkidle')
  await page.screenshot({ path: shot('10_cnn_rerun_same_pair'), fullPage: true })
})

test('03 model comparison shows the real benchmark and live sample evaluation', async ({ page }) => {
  await page.goto('/compare')
  await expect(page.getByRole('heading', { name: /LEVIR-CD — 0.5 m/ })).toBeVisible()
  await expect(page.getByRole('heading', { name: /OSCD — real Sentinel-2/ })).toBeVisible()
  await expect(page.getByText(/Domain shift/)).toBeVisible()
  await expect(page.getByText('Benchmark table')).toHaveCount(2)
  await page.getByRole('button', { name: /run now/i }).click()
  await expect(page.getByText(/OSCD samples/).first()).toBeVisible({ timeout: 120_000 })
  await expect(page.getByText(/LEVIR-CD samples/).first()).toBeVisible()
  await page.waitForTimeout(800)
  await page.screenshot({ path: shot('11_model_comparison'), fullPage: true })
})

test('04 manual upload of a GeoTIFF pair gives georeferenced results on the map', async ({ page }) => {
  await page.goto('/new?source=upload')
  const inputs = page.locator('input[type=file]')
  await inputs.nth(0).setInputFiles(path.join(samples, 'sentinel2/bengaluru_north_t1.tif'))
  await inputs.nth(1).setInputFiles(path.join(samples, 'sentinel2/bengaluru_north_t2.tif'))
  await page.getByRole('button', { name: /run change detection/i }).click()
  await expect(page.getByTestId('stat-Changed pixels')).toBeVisible({ timeout: 90_000 })
  await expect(page.getByText('EPSG:32643')).toBeVisible()
  // automatic model choice: 10 m GeoTIFFs get the Sentinel-2 model, so no domain-mismatch warning
  await expect(page.getByText('Siamese Swin Transformer (Sentinel-2)').first()).toBeVisible()
  await expect(page.getByText(/out-of-distribution/)).toHaveCount(0)
  await expect(page.getByText(/No ground-truth mask was provided/)).toBeVisible()
  await expect(page.getByTestId('stat-F1-score')).toHaveCount(0)
  await page.getByRole('tab', { name: 'Map' }).click()
  await expect(page.locator('.leaflet-container')).toBeVisible()
  await page.waitForTimeout(2500)
  await page.screenshot({ path: shot('12_geotiff_result_on_map'), fullPage: true })
  const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('link', { name: 'Change mask (GeoTIFF)' }).click()])
  expect(download.suggestedFilename()).toMatch(/mask\.tif$/)
})

test('05 error handling: mismatched image sizes are rejected with a clear message', async ({ page }) => {
  await page.goto('/new?source=upload')
  const inputs = page.locator('input[type=file]')
  await inputs.nth(0).setInputFiles(path.join(samples, 'levir/test_45_t1.png'))
  await inputs.nth(1).setInputFiles(path.join(samples, 'sentinel2/bengaluru_north_t2.preview.png'))
  await page.getByRole('button', { name: /run change detection/i }).click()
  await expect(page.getByText('The analysis could not be started')).toBeVisible()
  await expect(page.getByText('IMAGE_DIMENSION_MISMATCH')).toBeVisible()
  await page.screenshot({ path: shot('13_error_dimension_mismatch'), fullPage: true })

  await inputs.nth(1).setInputFiles({ name: 'notes.txt', mimeType: 'text/plain', buffer: Buffer.from('not an image') })
  await expect(page.getByText(/Unsupported file type/)).toBeVisible()
  await page.screenshot({ path: shot('14_error_unsupported_file'), fullPage: true })
})

test('06 history, overview and research pages reflect real state', async ({ page }) => {
  await page.goto('/history')
  await expect(page.getByRole('table')).toBeVisible()
  await expect(page.getByText('completed').first()).toBeVisible()
  await page.screenshot({ path: shot('15_analysis_history'), fullPage: true })
  await page.goto('/')
  await expect(page.getByTestId('stat-Total analyses')).not.toHaveText('0')
  await page.waitForLoadState('networkidle')
  await page.screenshot({ path: shot('16_overview_dashboard'), fullPage: true })
  await page.goto('/research')
  await expect(page.getByRole('heading', { name: 'Literature' })).toBeVisible()
  await page.screenshot({ path: shot('17_research_and_models'), fullPage: true })
})

test('07 satellite map: live Sentinel-2 search (online only)', async ({ page, request }) => {
  const probe = await request.post('/api/satellite/search', {
    data: { provider: 'earth_search', bbox: { west: 77.6, south: 13.09, east: 77.66, north: 13.14 }, start: '2019-01-01', end: '2019-03-31', max_cloud_cover: 20, limit: 3 },
  })
  test.skip(!probe.ok(), 'Satellite catalogue unreachable (offline) - optional online capability')
  await page.goto('/map')
  await expect(page.locator('.leaflet-container')).toBeVisible()
  // zoom to one district first: a box drawn on the all-India view exceeds the 25 km limit
  await page.getByLabel('State or Union Territory').selectOption('Karnataka')
  await page.waitForTimeout(1000) // Leaflet ignores a new zoom while one is still animating
  await page.getByLabel('District', { exact: true }).selectOption('Bengaluru Urban')
  await page.waitForTimeout(1500)
  await page.getByRole('button', { name: /draw area/i }).click()
  const box = (await page.locator('.leaflet-container').boundingBox())!
  await page.mouse.move(box.x + box.width * 0.45, box.y + box.height * 0.42)
  await page.mouse.down()
  await page.mouse.move(box.x + box.width * 0.53, box.y + box.height * 0.49, { steps: 8 })
  await page.mouse.up()
  // the area must match the drag (8% x 7% of the map), i.e. the page did not scroll under the pointer
  const [, width, height] = (await page.getByText(/^AOI /).innerText()).match(/AOI ([\d.]+) × ([\d.]+) km/)!.map(Number)
  expect(width / height).toBeCloseTo((box.width * 0.08) / (box.height * 0.07), 0)
  await page.getByRole('button', { name: /find candidate scenes/i }).click()
  await expect(page.getByRole('radiogroup', { name: /earlier/ }).getByRole('radio').first()).toBeVisible({ timeout: 60_000 })
  await page.waitForTimeout(1500)
  await page.screenshot({ path: shot('18_satellite_map_candidates'), fullPage: true })
})

test('08 real Sentinel-2 test city with ground truth: OSCD-trained transformer on the map', async ({ page }) => {
  await page.goto('/new')
  await page.getByRole('tab', { name: /bundled samples/i }).click()
  await page.getByRole('button', { name: /OSCD lasvegas/ }).click()
  // selecting a Sentinel-2 sample switches to the Sentinel-2 model automatically
  await expect(page.getByRole('radio', { name: /Siamese Swin Transformer \(Sentinel-2\)/ })).toHaveAttribute('aria-checked', 'true')
  await page.getByRole('button', { name: /run change detection/i }).click()
  await expect(page.getByTestId('stat-F1-score')).toBeVisible({ timeout: 90_000 })
  const f1 = Number.parseFloat((await page.getByTestId('stat-F1-score').innerText()).replace('%', ''))
  expect(f1).toBeGreaterThan(30) // measured against OSCD ground truth on a held-out test city
  await expect(page.getByText(/out-of-distribution/)).toHaveCount(0)
  await page.getByRole('tab', { name: 'Ground truth' }).click()
  await page.waitForLoadState('networkidle')
  await page.screenshot({ path: shot('19_oscd_lasvegas_ground_truth'), fullPage: true })
  await page.getByRole('tab', { name: 'Map' }).click()
  await expect(page.locator('.leaflet-container')).toBeVisible()
  await page.waitForTimeout(2500)
  await page.screenshot({ path: shot('20_oscd_lasvegas_on_map'), fullPage: true })
})

test('09 Bengaluru Sentinel-2 pair now produces detections with the Sentinel-2 model', async ({ page }) => {
  await page.goto('/new')
  await page.getByRole('tab', { name: /bundled samples/i }).click()
  await page.getByRole('button', { name: /north Bengaluru/ }).click()
  await page.getByRole('button', { name: /run change detection/i }).click()
  await expect(page.getByTestId('stat-Changed pixels')).toBeVisible({ timeout: 90_000 })
  const changed = Number.parseFloat((await page.getByTestId('stat-Changed pixels').innerText()).replace('%', ''))
  expect(changed).toBeGreaterThan(0)
  await expect(page.getByText(/out-of-distribution/)).toHaveCount(0)
  await page.getByRole('tab', { name: 'Map' }).click()
  await page.waitForTimeout(2500)
  await page.screenshot({ path: shot('21_bengaluru_sentinel2_model_on_map'), fullPage: true })
})

test('10 the reveal plays once for a new result and never again', async ({ page }) => {
  const skip = page.getByRole('button', { name: 'Skip animation' })
  await page.goto('/new?source=sample')
  await page.getByRole('button', { name: /north Bengaluru/ }).click()
  await page.getByRole('button', { name: /run change detection/i }).click()
  await expect(skip).toBeVisible({ timeout: 90_000 })
  await expect(page.getByTestId('stat-Changed pixels')).toContainText('%') // figures do not wait for the animation
  await expect(skip).toHaveCount(0, { timeout: 10_000 }) // ends by itself
  const url = page.url()

  // a threshold change, a refresh and a later visit must all show the finished state directly
  const replayed = async (act: () => Promise<unknown>) => {
    await page.evaluate(() => {
      const w = window as unknown as { seen: boolean }
      w.seen = false
      new MutationObserver(() => { if (document.body.innerText.includes('Skip animation')) w.seen = true }).observe(document.body, { childList: true, subtree: true })
    })
    await act()
    await page.waitForTimeout(1500)
    return page.evaluate(() => (window as unknown as { seen?: boolean }).seen ?? false)
  }
  const before = await page.getByTestId('stat-Changed pixels').innerText()
  expect(await replayed(async () => {
    await page.locator('#res-threshold').fill('0.6')
    await expect(page.getByTestId('stat-Changed pixels')).not.toHaveText(before, { timeout: 15_000 })
  })).toBe(false)
  expect(await replayed(async () => {
    await page.getByRole('link', { name: 'Analysis History' }).click()
    await page.locator(`a[href="${new URL(url).pathname}"]`).click()
    await expect(page.getByTestId('stat-Changed pixels')).toBeVisible()
  })).toBe(false)
  await page.reload()
  await expect(page.getByTestId('stat-Changed pixels')).toBeVisible()
  await expect(skip).toHaveCount(0)
})

test('11 the bundled Bengaluru pair runs offline straight from New Analysis', async ({ page, baseURL }) => {
  const host = new URL(baseURL!).host
  await page.route((url) => url.protocol.startsWith('http') && url.host !== host, (route) => route.abort())
  await page.setViewportSize({ width: 1536, height: 730 }) // a laptop browser window
  await page.goto('/new')
  await expect(page.getByRole('button', { name: /north Bengaluru/ })).toHaveAttribute('aria-pressed', 'true')
  const run = page.getByRole('button', { name: /run change detection/i })
  await expect(run).toBeInViewport({ ratio: 1 }) // reachable without scrolling
  await run.click()
  await expect(page.getByTestId('stat-Changed pixels')).toContainText('%', { timeout: 90_000 })
  await expect(page.getByText(/analysis queued/i)).toHaveCount(0)
  await page.getByRole('tab', { name: 'Map' }).click()
  await expect(page.getByRole('list', { name: 'Map legend' })).toContainText('Predicted change')
  await expect(page.getByText(/Background map unavailable offline/)).toBeVisible()
  await expect(page.locator('.leaflet-image-layer')).toHaveCount(2) // later image and change overlay
})

test('12 dashboard, benchmarks and research work offline, on desktop and mobile', async ({ page, baseURL }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  const host = new URL(baseURL!).host
  await page.route((url) => url.protocol.startsWith('http') && url.host !== host, (route) => route.abort())
  const sideways = () => page.evaluate(() => { const m = document.querySelector('main')!; return m.scrollWidth - m.clientWidth })
  for (const [width, height, name] of [[1440, 900, 'desktop'], [390, 844, 'mobile']] as const) {
    await page.setViewportSize({ width, height })
    await page.goto('/')
    await expect(page.getByRole('heading', { name: 'How far to trust it' })).toBeVisible()
    await expect(page.getByRole('img', { name: /Map of India/ })).toBeVisible()
    await page.screenshot({ path: shot(`22_dashboard_${name}`) })
    expect(await sideways()).toBe(0)

    await page.getByRole('link', { name: 'Compare', exact: true }).click()
    await expect(page).toHaveURL(/\/compare$/)
    // the legend follows the bars: transformer first
    const legend = page.locator('.recharts-legend-item-text')
    await expect(legend).toHaveText(['Siamese Swin Transformer', 'FC-Siam-diff (CNN baseline)', 'Siamese Swin Transformer (Sentinel-2)', 'FC-Siam-diff CNN (Sentinel-2)'])
    await page.getByRole('button', { name: 'OSCD', exact: true }).click()
    await expect(page.getByRole('heading', { name: /OSCD — real Sentinel-2/ })).toBeInViewport()
    await expect(page.getByRole('rowheader', { name: 'Montpellier' })).toBeVisible()
    await page.screenshot({ path: shot(`23_benchmarks_${name}`) })
    expect(await sideways()).toBe(0)

    await page.getByRole('link', { name: 'Architecture and literature' }).click()
    await expect(page).toHaveURL(/\/research$/)
    await expect(page.getByRole('heading', { name: 'Siamese Swin Transformer (Sentinel-2)' })).toBeVisible()
    await page.screenshot({ path: shot(`24_research_${name}`) })
    expect(await sideways()).toBe(0)
  }
  expect(errors).toEqual([])
})

test('13 on a phone the reveal waits until the imagery is on screen', async ({ page }) => {
  const skip = page.getByRole('button', { name: 'Skip animation' })
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/new?source=sample')
  await page.getByRole('button', { name: /north Bengaluru/ }).click()
  await page.getByRole('button', { name: /run change detection/i }).click()
  await expect(page.getByTestId('stat-Changed pixels')).toBeVisible({ timeout: 90_000 })
  await page.waitForTimeout(4000) // longer than the whole reveal
  await expect(skip).toHaveCount(1)
  await expect(page.locator('.scan-line')).toHaveCount(0) // has not begun
  const imagery = page.getByRole('img', { name: 'T1 · before' })
  await expect(imagery).toHaveCSS('clip-path', 'inset(0px 0% 0px 0px)')
  await imagery.evaluate((el) => el.scrollIntoView({ block: 'center' }))
  await expect(page.locator('.scan-line')).toHaveCount(1)
  await expect(imagery).toBeInViewport({ ratio: 0.9 })
  await expect(skip).toHaveCount(0, { timeout: 5_000 }) // plays once and ends by itself
  await expect(imagery).toHaveCSS('clip-path', 'inset(0px 50% 0px 0px)')
})
