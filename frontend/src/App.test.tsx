import { fireEvent, render, screen, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { App } from './App'
import type { DemoAnalysis } from './lib/api'

vi.mock('./lib/api', () => ({
  runDemoAnalysis: vi.fn(),
  fetchMeta: vi.fn(),
  fetchDatasetList: vi.fn().mockImplementation(() => Promise.resolve([])),
  fetchDataset: vi.fn(),
  runDatasetAnalysis: vi.fn(),
  uploadDataset: vi.fn(),
  DemoAnalysis: vi.fn(),
  DatasetAnalysisResponse: vi.fn(),
  MechanismProbabilities: vi.fn(),
  ParameterEstimates: vi.fn(),
  PosteriorSummary: vi.fn(),
  EIGCandidate: vi.fn(),
  Recommendation: vi.fn(),
  EIGTolerances: vi.fn(),
  ParameterSummary: vi.fn(),
  ModelComparisonEntry: vi.fn(),
  ParameterGrids: vi.fn(),
  TrajectoryPoint: vi.fn(),
  ObservationRecord: vi.fn(),
  MapState: vi.fn(),
  Hypothesis: vi.fn(),
  HypothesisMeta: vi.fn(),
  HYPOTHESES: vi.fn(),
  HYPOTHESIS_BY_VALUE: vi.fn(),
}))

import { runDemoAnalysis } from './lib/api'

const RESULT: DemoAnalysis = {
  provenance: 'synthetic',
  run_metadata: {
    provenance: 'synthetic',
    seed: 7,
    model_version: 'mvp-synthetic-1',
    code_version: '0.1.0',
    created_at: '2026-01-01T00:00:00Z',
    config: {},
  },
  input: {
    generating_hypothesis: 'selection',
    population_size: 50,
    initial_copies: 10,
    generations: 60,
    seed: 7,
    selection_coefficient: 0.02,
    mutation_forward_rate: 0.01,
    mutation_backward_rate: 0.01,
    migration_rate: 0.1,
    source_frequency: 0.5,
    observation_generations: [5, 10],
    sample_size: 25,
    candidate_generations: [45, 50],
    future_sample_size: 25,
  },
  generating_model: 'selection',
  generating_parameters: { selection_coefficient: 0.02 },
  latent_trajectory: [
    { generation: 0, focal_copies: 10, focal_frequency: 0.2 },
    { generation: 1, focal_copies: 11, focal_frequency: 0.22 },
  ],
  observations: [
    {
      generation: 1,
      focal_count: 5,
      sample_size: 25,
      observed_frequency: 0.2,
    },
  ],
  model_comparison: [
    { hypothesis: 'drift', log_evidence: -10.1, posterior: 0.4 },
    { hypothesis: 'selection', log_evidence: -10.2, posterior: 0.3 },
    { hypothesis: 'mutation', log_evidence: -10.3, posterior: 0.2 },
    { hypothesis: 'migration', log_evidence: -10.4, posterior: 0.1 },
  ],
  parameter_grids: {
    selection: [-0.03, -0.01, 0.01, 0.03],
    mutation: [
      [0.01, 0.01],
      [0.02, 0.02],
      [0.01, 0],
      [0, 0.01],
    ],
    migration: [
      [0.05, 0.2],
      [0.05, 0.8],
      [0.1, 0.2],
      [0.1, 0.8],
    ],
    drift: [],
    model_family_prior: { drift: 0.25, selection: 0.25, mutation: 0.25, migration: 0.25 },
    within_family_prior: 'equal normalized weight over each fixed grid',
  },
  eig_candidates: [
    { generation: 45, eig: 0.02, tied_for_maximum: false, near_tied_for_maximum: false },
    { generation: 50, eig: 0.03, tied_for_maximum: false, near_tied_for_maximum: false },
  ],
  recommendation: {
    generation: 50,
    eig: 0.03,
    tied_for_maximum: false,
    near_tied_for_maximum: false,
    note: 'Selected at maximum EIG among the supplied feasible times.',
  },
  eig_tolerances: {
    tie_tolerance: 1e-12,
    near_tie_tolerance: 1e-6,
    numerical_note: 'Finite-precision EIG values are returned unclamped.',
  },
  warnings: [],
  assumptions: [
    'This is a synthetic demonstration, not biological validation.',
    'The four candidate hypotheses are standalone statistical models, not mutually exclusive biological mechanisms.',
  ],
}

const mockedRunDemoAnalysis = vi.mocked(runDemoAnalysis)

describe('App', () => {
  beforeEach(() => {
    mockedRunDemoAnalysis.mockReset()
  })

  it('renders the functional simulation form by default', () => {
    render(<App />)
    expect(screen.getByText('EvoProbe')).toBeInTheDocument()
    expect(
      screen.getByRole('heading', { name: 'Simulation configuration' }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole('button', { name: 'Run surveillance analysis' }),
    ).toBeInTheDocument()
    expect(screen.getAllByTestId('hypothesis-visual')).toHaveLength(4)
    expect(screen.getByText('Conceptual illustration')).toBeInTheDocument()
    expect(
      screen.queryByRole('heading', { name: 'Analysis results & interpretation' }),
    ).not.toBeInTheDocument()
  })

  it('switches conditional parameters and resets configured defaults', () => {
    render(<App />)
    const populationInput = screen.getByRole('spinbutton', {
      name: /Population size/,
    })
    fireEvent.change(populationInput, { target: { value: '80' } })
    expect(populationInput).toHaveValue(80)

    fireEvent.click(screen.getByRole('button', { name: /Recurrent mutation/ }))
    expect(screen.getByLabelText(/Forward mutation rate/)).toBeInTheDocument()
    expect(screen.queryByLabelText(/Selection coefficient/)).not.toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Reset defaults' }))
    expect(populationInput).toHaveValue(50)
    expect(screen.getByLabelText(/Selection coefficient/)).toBeInTheDocument()
  })

  it('shows an empty results screen before an analysis is run', () => {
    render(<App />)
    fireEvent.click(screen.getByRole('button', { name: 'Analysis results' }))
    expect(
      screen.getByRole('heading', { name: 'No analysis results yet' }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole('button', { name: 'Go to configuration' }),
    ).toBeInTheDocument()
  })

  it('renders successful analysis results with disclosure and limitations', async () => {
    mockedRunDemoAnalysis.mockResolvedValue(RESULT)
    render(<App />)
    fireEvent.click(
      screen.getByRole('button', { name: 'Run surveillance analysis' }),
    )

    expect(
      await screen.findByRole('heading', {
        name: 'Analysis results & interpretation',
      }),
    ).toBeInTheDocument()
    expect(screen.getByTestId('provenance-badge')).toHaveTextContent(
      'Demonstration run — simulated data',
    )
    expect(screen.getByText('Demonstration mode')).toBeInTheDocument()
    expect(screen.getAllByText('Gen 50').length).toBeGreaterThan(0)
    const meaning = screen.getByRole('region', {
      name: 'What do these results mean?',
    })
    expect(
      within(meaning).getByText(/Genetic drift \(M1\) has the strongest posterior support/),
    ).toBeInTheDocument()
    expect(
      within(meaning).getByText(/No hypothesis holds a majority of the posterior mass/),
    ).toBeInTheDocument()
    expect(
      within(meaning).getByText(
        /Generation 50 is the most informative of 2 configured candidate sampling times/,
      ),
    ).toBeInTheDocument()
    expect(within(meaning).getByText('1 sample')).toBeInTheDocument()
    expect(within(meaning).getByText('4 models')).toBeInTheDocument()
    expect(
      screen.getByRole('heading', { name: 'Bayesian posterior comparison' }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole('heading', { name: 'EIG across candidate sampling times' }),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/Current scope: this demonstration uses simulated observations/),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        'The four candidate hypotheses are standalone statistical models, not mutually exclusive biological mechanisms.',
      ),
    ).toBeInTheDocument()
    expect(
      screen.queryByText('This is a synthetic demonstration, not biological validation.'),
    ).not.toBeInTheDocument()
  })

  it('derives the plain-language summary from returned values', async () => {
    mockedRunDemoAnalysis.mockResolvedValue({
      ...RESULT,
      model_comparison: [
        { hypothesis: 'selection', log_evidence: -8.8, posterior: 0.62 },
        { hypothesis: 'drift', log_evidence: -9.4, posterior: 0.21 },
        { hypothesis: 'mutation', log_evidence: -10.1, posterior: 0.11 },
        { hypothesis: 'migration', log_evidence: -10.8, posterior: 0.06 },
      ],
      recommendation: {
        ...RESULT.recommendation,
        generation: 45,
        eig: 0.02,
      },
    })
    render(<App />)
    fireEvent.click(
      screen.getByRole('button', { name: 'Run surveillance analysis' }),
    )

    await screen.findByRole('heading', {
      name: 'Analysis results & interpretation',
    })
    const meaning = screen.getByRole('region', {
      name: 'What do these results mean?',
    })

    expect(
      within(meaning).getByText(
        /Positive selection \(M2\) has the strongest posterior support at 0.620/,
      ),
    ).toBeInTheDocument()
    expect(
      within(meaning).getByText(
        /Generation 45 is the most informative of 2 configured candidate sampling times/,
      ),
    ).toBeInTheDocument()
    expect(within(meaning).getByText('Gen 45')).toBeInTheDocument()
  })

  it('keeps methodology and limitations collapsed until opened', async () => {
    mockedRunDemoAnalysis.mockResolvedValue(RESULT)
    render(<App />)
    fireEvent.click(
      screen.getByRole('button', { name: 'Run surveillance analysis' }),
    )

    await screen.findByRole('heading', {
      name: 'Analysis results & interpretation',
    })

    const summary = screen.getByText('Methodology & Limitations')
    const details = summary.closest('details')
    expect(details).not.toBeNull()
    expect(details).not.toHaveAttribute('open')

    fireEvent.click(summary)
    expect(details).toHaveAttribute('open')
    expect(
      screen.getByText(/Current scope: this demonstration uses simulated observations/),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        'The four candidate hypotheses are standalone statistical models, not mutually exclusive biological mechanisms.',
      ),
    ).toBeInTheDocument()
  })

  it('returns to configuration after a completed run', async () => {
    mockedRunDemoAnalysis.mockResolvedValue(RESULT)
    render(<App />)
    fireEvent.click(
      screen.getByRole('button', { name: 'Run surveillance analysis' }),
    )
    await screen.findByRole('heading', {
      name: 'Analysis results & interpretation',
    })
    fireEvent.click(screen.getByRole('button', { name: 'Edit configuration' }))
    expect(
      screen.getByRole('heading', { name: 'Simulation configuration' }),
    ).toBeInTheDocument()
  })

  it('renders a backend error state', async () => {
    mockedRunDemoAnalysis.mockRejectedValue(new Error('Backend rejected input'))
    render(<App />)
    fireEvent.click(
      screen.getByRole('button', { name: 'Run surveillance analysis' }),
    )

    expect(await screen.findByRole('alert')).toHaveTextContent('Backend rejected input')
    expect(
      screen.queryByRole('heading', { name: 'Analysis results & interpretation' }),
    ).not.toBeInTheDocument()
  })
})
