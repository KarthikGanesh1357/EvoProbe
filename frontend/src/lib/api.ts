export type Provenance = 'synthetic' | 'real' | 'mixed'
export type Hypothesis = 'drift' | 'selection' | 'mutation' | 'migration'
export interface MapState {
  values: number[]
  probabilities: number[]
}

export interface ApiMeta {
  version: string
  phase: string
  scientific_ready: boolean
  provenance_labels: Provenance[]
  capabilities: string[]
}

export interface DemoAnalyzeRequest {
  generating_hypothesis: Hypothesis
  population_size: number
  initial_copies: number
  generations: number
  seed: number
  selection_coefficient: number
  mutation_forward_rate: number
  mutation_backward_rate: number
  migration_rate: number
  source_frequency: number
  observation_generations: number[]
  sample_size: number
  candidate_generations: number[]
  future_sample_size: number | null
}

export interface RunMetadata {
  provenance: Provenance
  seed: number
  model_version: string
  code_version: string
  created_at: string
  config: Record<string, unknown>
}

export interface TrajectoryPoint {
  generation: number
  focal_copies: number
  focal_frequency: number
}

export interface ObservationRecord {
  generation: number
  focal_count: number
  sample_size: number
  observed_frequency: number
}

export interface ModelComparisonEntry {
  hypothesis: Hypothesis
  log_evidence: number
  posterior: number
}

export interface ParameterGrids {
  selection: number[]
  mutation: number[][]
  migration: number[][]
  drift: number[]
  model_family_prior: Record<string, number>
  within_family_prior: string
}

export interface EIGCandidate {
  generation: number
  eig: number
  tied_for_maximum: boolean
  near_tied_for_maximum: boolean
}

export interface Recommendation {
  generation: number
  eig: number
  tied_for_maximum: boolean
  near_tied_for_maximum: boolean
  note: string
}

export interface EIGTolerances {
  tie_tolerance: number
  near_tie_tolerance: number
  numerical_note: string
}

export interface DatasetAnalysisResponse {
  provenance: Provenance
  run_metadata: RunMetadata
  dataset_id: string
  dataset_name: string
  generating_model: Hypothesis
  generating_parameters: Record<string, number>
  latent_trajectory: TrajectoryPoint[]
  observations: ObservationRecord[]
  model_comparison: ModelComparisonEntry[]
  mechanism_probabilities: {
    mutation: number
    migration: number
    selection: number
    all_inactive: number
  }
  parameter_estimates: {
    selection_coefficient: MapState
    forward_mutation_rate: MapState
    backward_mutation_rate: MapState
    migration_rate: MapState
    source_frequency: MapState
  }
  posterior_summary: {
    max_posterior: number
    posterior_entropy: number
    effective_parameterizations: number
    all_off_posterior: number
  }
  parameter_summaries: ParameterSummary[]
  eig_candidates: EIGCandidate[]
  recommendation: Recommendation
  eig_tolerances: EIGTolerances
  warnings: string[]
  assumptions: string[]
  input: {
    future_sample_size: number | null
    generations: number[]
    sample_size: number
    candidate_generations?: number[]
  }
}

export interface DemoAnalysis {
  provenance: Provenance
  run_metadata: RunMetadata
  input: DemoAnalyzeRequest
  generating_model: Hypothesis
  generating_parameters: Record<string, number>
  latent_trajectory: TrajectoryPoint[]
  observations: ObservationRecord[]
  model_comparison: ModelComparisonEntry[]
  parameter_grids: ParameterGrids
  eig_candidates: EIGCandidate[]
  recommendation: Recommendation
  eig_tolerances: EIGTolerances
  warnings: string[]
  assumptions: string[]
}

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`)
  if (!response.ok) {
    throw new Error(`Request failed: ${response.status} ${path}`)
  }
  return (await response.json()) as T
}

function formatValidationIssue(issue: unknown): string | null {
  if (typeof issue !== 'object' || issue === null) {
    return null
  }
  const record = issue as Record<string, unknown>
  if (typeof record.msg !== 'string') {
    return null
  }
  const location = Array.isArray(record.loc)
    ? record.loc
        .filter(
          (part): part is string | number =>
            typeof part === 'string' || typeof part === 'number',
        )
        .join('.')
    : ''
  return location ? `${location}: ${record.msg}` : record.msg
}

function formatErrorDetail(detail: unknown): string | null {
  if (typeof detail === 'string') {
    return detail
  }
  if (!Array.isArray(detail)) {
    return null
  }
  const issues = detail
    .map(formatValidationIssue)
    .filter((issue): issue is string => issue !== null)
  return issues.length > 0 ? issues.join('; ') : null
}

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!response.ok) {
    let detail = `Request failed: ${response.status} ${path}`
    try {
      const errorBody = (await response.json()) as { detail?: unknown }
      const formattedDetail = formatErrorDetail(errorBody.detail)
      if (formattedDetail !== null) {
        detail = formattedDetail
      }
    } catch {
      // Keep the status-based message when the response is not JSON.
    }
    throw new Error(detail)
  }
  return (await response.json()) as T
}

export function fetchMeta(): Promise<ApiMeta> {
  return getJson<ApiMeta>('/api/v1/meta')
}

export function runDemoAnalysis(
  request: DemoAnalyzeRequest,
): Promise<DemoAnalysis> {
  return postJson<DemoAnalysis>('/api/v1/demo/analyze', request)
}

export function runDatasetAnalysis(
  request: {dataset_id: string; candidate_generations?: number[]; future_sample_size?: number},
): Promise<DatasetAnalysisResponse> {
  return postJson<DatasetAnalysisResponse>('/api/v1/dataset/analyze', request)
}
