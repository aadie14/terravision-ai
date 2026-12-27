import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { Finding, Masthead } from '../components/Finding'
import type { AnalysisResults } from '../lib/types'

const make = (inputs: object, geospatial: object | null) => ({
  analysis: { inputs },
  results: {
    statistics: { changed_pixels: 245, total_pixels: 1000, changed_fraction: 0.245, changed_percent: 24.5, region_count: 7, mean_probability_in_change: 0.78 },
    geospatial, georeferenced: Boolean(geospatial), threshold: 0.2, image: { width: 50, height: 20 }, location: null,
    inference: { tiles: 4, seconds: 1.5, device: 'cuda' },
    model: { display_name: 'Siamese Swin Transformer', parameters: 29976299, checkpoint: { val_f1: 0.45 } },
  },
}) as unknown as AnalysisResults

describe('the finding', () => {
  it('states share, area and regions from the stored result', () => {
    const { container } = render(<Finding data={make({ t1_date: '2019-03-15', t2_date: '2025-02-06' }, { changed_area_m2: 24500 })} color="red" fresh={false} />)
    expect(screen.getByTestId('stat-Changed pixels')).toHaveTextContent('24.50%')
    expect(screen.getByTestId('stat-Changed area')).toHaveTextContent('2.45 ha')
    expect(screen.getByTestId('stat-Detected regions')).toHaveTextContent('7')
    expect(screen.getByText(/between 15 Mar 2019 and 6 Feb 2025/)).toBeInTheDocument()
    const cells = [...container.querySelectorAll('.share-cell')]
    expect(cells).toHaveLength(25)
    expect(Number(cells[24].getAttribute('width'))).toBeCloseTo(4.5)
  })
  it('gives no area and no dates when the imagery carries none', () => {
    const data = make({}, null)
    render(<><Masthead data={data} fresh={false} /><Finding data={data} color="red" fresh={false} /></>)
    expect(screen.getByTestId('stat-Changed area')).toHaveTextContent('n/a')
    expect(screen.getAllByText('Date not supplied')).toHaveLength(2)
    expect(screen.getByText(/between the two images/)).toBeInTheDocument()
    expect(screen.queryByText('Analysis complete.')).not.toBeInTheDocument()
  })
  it('shows a location the user declared, marked as such', () => {
    render(<Masthead data={make({ location: { state: 'Karnataka', district: 'Mysuru' } }, null)} fresh={false} />)
    expect(screen.getByText('Mysuru, Karnataka')).toHaveTextContent('declared by user')
  })
})
