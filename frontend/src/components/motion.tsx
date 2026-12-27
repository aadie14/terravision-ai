import type { ComponentPropsWithoutRef } from 'react'

import { useCountUp, useReveal } from '../lib/motion'

/** A block whose bars, dots or stages (see "Entrances" in index.css) play when it is first scrolled into view. */
export function Reveal(props: ComponentPropsWithoutRef<'div'>) {
  return <div ref={useReveal<HTMLDivElement>()} {...props} />
}

export function Counter({ value, format }: { value: number; format: (value: number) => string }) {
  return <span ref={useCountUp<HTMLSpanElement>(value, format)} className="tabular">{format(value)}</span>
}
