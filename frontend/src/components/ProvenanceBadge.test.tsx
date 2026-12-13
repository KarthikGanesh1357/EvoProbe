import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { ProvenanceBadge } from './ProvenanceBadge'

describe('ProvenanceBadge', () => {
  it.each([
    ['synthetic', 'Demonstration run — simulated data'],
    ['real', 'Real data'],
    ['mixed', 'Mixed data'],
  ] as const)('renders the %s label', (provenance, label) => {
    render(<ProvenanceBadge provenance={provenance} />)
    expect(screen.getByTestId('provenance-badge')).toHaveTextContent(label)
  })
})
