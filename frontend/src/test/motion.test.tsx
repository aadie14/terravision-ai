import { act, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ContourField } from '../components/ContourField'
import { Counter, Reveal } from '../components/motion'
import { usePointerEffects } from '../lib/motion'

let see: (() => void)[] = []
class Observer {
  constructor(callback: (entries: { isIntersecting: boolean }[]) => void) { see.push(() => callback([{ isIntersecting: true }])) }
  observe() {}
  disconnect() {}
}
const media = (reduced: boolean, mouse = true) => (query: string) => ({
  matches: query.includes('hover') ? mouse : query.includes('no-preference') ? !reduced : reduced,
  addEventListener: vi.fn(), removeEventListener: vi.fn(),
})
const two = (v: number) => v.toFixed(2)

beforeEach(() => {
  see = []
  vi.useFakeTimers({ toFake: ['requestAnimationFrame', 'cancelAnimationFrame', 'performance'] })
  vi.stubGlobal('IntersectionObserver', Observer)
})
afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('entrances', () => {
  it('keeps the true figure until it is seen, then counts up to exactly that figure', () => {
    vi.stubGlobal('matchMedia', media(false))
    const { container, rerender } = render(<Counter value={36.257} format={two} />)
    expect(container).toHaveTextContent('36.26')
    act(() => see[0]())
    expect(container).toHaveTextContent('0.00')
    act(() => { vi.advanceTimersByTime(300) })
    expect(Number(container.textContent)).toBeGreaterThan(0)
    expect(Number(container.textContent)).toBeLessThan(36.257)
    act(() => { vi.advanceTimersByTime(1000) })
    expect(container).toHaveTextContent('36.26')
    rerender(<Counter value={36.257} format={two} />) // a poll without news
    expect(container).toHaveTextContent('36.26')
  })
  it('shows figures and blocks at once when motion is reduced', () => {
    vi.stubGlobal('matchMedia', media(true))
    render(<Reveal data-testid="block"><Counter value={5} format={two} /></Reveal>)
    expect(see).toHaveLength(0)
    expect(screen.getByTestId('block')).not.toHaveAttribute('data-reveal')
    expect(screen.getByTestId('block')).toHaveTextContent('5.00')
  })
  it('plays a block once it is seen', () => {
    vi.stubGlobal('matchMedia', media(false))
    render(<Reveal data-testid="block" />)
    expect(screen.getByTestId('block')).toHaveAttribute('data-reveal', 'wait')
    act(() => see[0]())
    expect(screen.getByTestId('block')).toHaveAttribute('data-reveal', 'play')
  })
})

describe('pointer effects', () => {
  const Page = () => { usePointerEffects(); return <ContourField /> }
  const listeners = () => {
    const live = new Set<unknown>()
    const add = window.addEventListener.bind(window), remove = window.removeEventListener.bind(window)
    vi.spyOn(window, 'addEventListener').mockImplementation(((type: string, fn: never, o: never) => { if (type === 'pointermove') live.add(fn); add(type, fn, o) }) as never)
    vi.spyOn(window, 'removeEventListener').mockImplementation(((type: string, fn: never, o: never) => { if (type === 'pointermove') live.delete(fn); remove(type, fn, o) }) as never)
    return live
  }
  it('removes every pointer listener when the page goes away', () => {
    vi.stubGlobal('matchMedia', media(false))
    const live = listeners()
    const { unmount } = render(<Page />)
    expect(live.size).toBeGreaterThan(0)
    unmount()
    expect(live.size).toBe(0)
  })
  it.each([['reduced motion', true, true], ['a touch screen', false, false]])('never listens with %s', (_, reduced, mouse) => {
    vi.stubGlobal('matchMedia', media(reduced, mouse))
    const live = listeners()
    render(<Page />)
    expect(live.size).toBe(0)
  })
})
