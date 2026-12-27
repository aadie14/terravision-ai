import { day } from './format'
import type { AnalysisResults } from './types'

interface Scene { acquired?: string }

/** Dates of the two images, when they are known: from the satellite scene, the sample or the person who uploaded. */
export function imageDates({ analysis }: AnalysisResults): { t1: string | null; t2: string | null } {
  const inputs = analysis.inputs as AnalysisResults['analysis']['inputs'] & { t1_scene?: Scene; t2_scene?: Scene }
  const read = (scene: Scene | undefined, date: string | null | undefined) => (scene?.acquired ? day(String(scene.acquired)) : date ? day(date) : null)
  return { t1: read(inputs.t1_scene, inputs.t1_date), t2: read(inputs.t2_scene, inputs.t2_date) }
}

export function changedAreaM2({ analysis, results }: AnalysisResults): number | null {
  if (results.geospatial) return results.geospatial.changed_area_m2
  return analysis.inputs.pixel_size_m ? results.statistics.changed_pixels * analysis.inputs.pixel_size_m ** 2 : null
}
