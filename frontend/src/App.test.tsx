import { render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { App } from './App'
import type { DatasetDetail, DatasetSummary } from './lib/api'

const dataset: DatasetSummary = {
  dataset_id: 'example_surveillance',
  name: 'Synthetic selection surveillance example',
  description: 'Synthetic methodology fixture.',
  provenance: 'synthetic',
  organism: 'Escherichia coli',
  ploidy: 'haploid',
  population_size: 60,
  allele_copy_count: 60,
  initial_copies: 12,
  group_count: 1,
  observation_count: 7,
  first_generation: 5,
  last_generation: 35,
  generation_unit: 'generation',
  candidate_generations: [40, 45, 50],
  source: 'EvoProbe synthetic simulation engine',
  license: 'CC0-1.0',
  version: '1.0.0',
  access_date: '2026-12-10',
  has_ground_truth: true,
}

const detail: DatasetDetail = {
  ...dataset,
  baseline: { generation: 0, focal_count: 6, sample_size: 40 },
  group_baselines: {},
  notes: ['Synthetic methodology fixture; not biological evidence.'],
  observations: [
    { generation: 5, focal_count: 5, sample_size: 30, group: 'all' },
    { generation: 10, focal_count: 2, sample_size: 30, group: 'all' },
  ],
}

const session = {
  session_id: 'agt_test',
  title: 'test',
  created_at: '2026-12-15T00:00:00+00:00',
  updated_at: '2026-12-15T00:00:00+00:00',
  message_count: 0,
}

function jsonResponse(body: unknown): Promise<Response> {
  return Promise.resolve({ ok: true, json: () => Promise.resolve(body) } as Response)
}

beforeEach(() => {
  localStorage.clear()
  vi.stubGlobal(
    'fetch',
    vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith('/api/v1/datasets')) return jsonResponse([dataset])
      if (url.includes('/api/v1/datasets/example_surveillance')) return jsonResponse(detail)
      if (url.endsWith('/api/v1/agent/sessions')) {
        return jsonResponse(init?.method === 'POST' ? session : [session])
      }
      if (url.includes('/api/v1/agent/sessions/agt_test'))
        return jsonResponse({ ...session, messages: [] })
      return jsonResponse({})
    }),
  )
})

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('App', () => {
  it('renders the curated dataset list from the API', async () => {
    render(<App />)
    expect(
      await screen.findByRole('heading', { name: 'Synthetic selection surveillance example' }),
    ).toBeInTheDocument()
    expect(screen.getByText('example_surveillance')).toBeInTheDocument()
    for (const badge of screen.getAllByTestId('provenance-badge')) {
      expect(badge).toHaveTextContent('Demonstration run — simulated data')
    }
  })
})
