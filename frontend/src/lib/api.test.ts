import { afterEach, describe, expect, it, vi } from 'vitest'

import { runDemoAnalysis, type DemoAnalyzeRequest } from './api'

const REQUEST: DemoAnalyzeRequest = {
  generating_hypothesis: 'selection',
  population_size: 50,
  initial_copies: 10,
  generations: 60,
  seed: 0,
  selection_coefficient: 0.02,
  mutation_forward_rate: 0.01,
  mutation_backward_rate: 0.01,
  migration_rate: 0.1,
  source_frequency: 0.5,
  observation_generations: [5, 10, 15, 20, 25, 30, 35, 40],
  sample_size: 25,
  candidate_generations: [45, 50, 55, 60],
  future_sample_size: 25,
}

describe('runDemoAnalysis', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('reports structured validation issues from the backend', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: false,
        status: 422,
        json: async () => ({
          detail: [
            {
              loc: ['body', 'candidate_generations'],
              msg: 'candidate generations must be strictly after the final observation',
              type: 'value_error',
            },
          ],
        }),
      }),
    )

    await expect(runDemoAnalysis(REQUEST)).rejects.toThrow(
      'body.candidate_generations: candidate generations must be strictly after the final observation',
    )
  })

  it('falls back to the HTTP status when the error detail is unusable', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: false,
        status: 500,
        json: async () => ({ detail: [{}] }),
      }),
    )

    await expect(runDemoAnalysis(REQUEST)).rejects.toThrow(
      'Request failed: 500 /api/v1/demo/analyze',
    )
  })
})
