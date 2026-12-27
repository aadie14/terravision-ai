/** Analyses started in this tab whose result has not been shown yet. Kept in memory on purpose: a refresh or a
 *  later visit finds nothing here, so the reveal can only play the first time a new result appears. */
const started = new Set<string>()

export function markStarted(id: string): void {
  started.add(id)
}

/** True once per started analysis. */
export function takeStarted(id: string): boolean {
  return started.delete(id)
}

export function prefersReducedMotion(): boolean {
  return typeof window.matchMedia !== 'function' || window.matchMedia('(prefers-reduced-motion: reduce)').matches
}
