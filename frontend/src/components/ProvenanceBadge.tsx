import type { Provenance } from '../lib/api'

const LABELS: Record<Provenance, string> = {
  synthetic: 'Demonstration run — simulated data',
  real: 'Real data',
  mixed: 'Mixed data',
}

export interface ProvenanceBadgeProps {
  provenance: Provenance
}

export function ProvenanceBadge({ provenance }: ProvenanceBadgeProps) {
  return (
    <span
      className={`provenance provenance--${provenance}`}
      data-testid="provenance-badge"
      role="status"
      title="Data provenance"
    >
      {LABELS[provenance]}
    </span>
  )
}
