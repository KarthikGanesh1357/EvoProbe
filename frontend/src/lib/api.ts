import type { Hypothesis } from './hypotheses'

export type Provenance = 'synthetic' | 'real' | 'mixed'
export type { Hypothesis }

export interface DatasetSummary {
  dataset_id: string
  name: string
  description: string
  provenance: Provenance
  organism: string
  ploidy: string
  population_size: number
  allele_copy_count: number
  initial_copies: number | null
  group_count: number
  observation_count: number
  first_generation: number
  last_generation: number
  generation_unit: string
  candidate_generations: number[]
  source: string
  license: string
  version: string
  access_date: string
  has_ground_truth: boolean
}

export interface Baseline {
  generation: number
  focal_count: number
  sample_size: number
}

export interface ObservationRecord extends Baseline {
  group: string
}

export interface DatasetDetail extends DatasetSummary {
  baseline: Baseline | null
  group_baselines: Record<string, Baseline>
  notes: string[]
  observations: ObservationRecord[]
}

export interface ParameterPosterior {
  parameters: number[]
  log_evidence: number
  posterior: number
}

export interface FamilyComparison {
  hypothesis: Hypothesis
  log_evidence: number
  posterior: number
  parameter_posteriors: ParameterPosterior[]
}

export interface Diagnostics {
  entropy_nats: number
  effective_models: number
  max_posterior: number
  max_posterior_hypothesis: Hypothesis
  runner_up_hypothesis: Hypothesis
  top_two_margin: number
  top_two_log_bayes_factor: number
  prior_sensitivity: Record<string, number>
  warnings: string[]
}

export interface AnalysisResponse {
  dataset_id: string
  provenance: Provenance
  model_version: string
  code_version: string
  seed: number | null
  organism: string
  ploidy: string
  population_size: number
  allele_copy_count: number
  initial_copies: number
  initial_generation: number
  parameter_scale: string
  groups: number
  family_prior: Record<string, number>
  log_marginal: number
  comparison: FamilyComparison[]
  diagnostics: Diagnostics
  warnings: string[]
}

export interface SamplingCandidate {
  generation: number
  eig: number
}

export interface SamplingResponse {
  dataset_id: string
  recommended_generation: number
  sample_size: number
  candidates: SamplingCandidate[]
  tied_generations: number[]
  near_tied_generations: number[]
  tie_tolerance: number
  near_tie_tolerance: number
  warnings: string[]
}

export interface CombinedAnalysisResponse {
  dataset_id: string
  provenance: Provenance
  model_version: string
  code_version: string
  seed: number | null
  allele_copy_count: number
  groups: number
  mechanism_probabilities: Record<string, number>
  all_off_posterior: number
  entropy_nats: number
  effective_parameterizations: number
  max_posterior: number
  max_posterior_parameters: Record<string, number>
  warnings: string[]
}

export interface AnalyzeRequest {
  dataset_id: string
  family_prior?: Record<Hypothesis, number>
  scale?: 'raw' | 'diffusion'
  allele_copy_count?: number
}

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

const API_BASE_URL: string =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? 'http://localhost:8000'

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  })
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: string } | null
    throw new ApiError(response.status, body?.detail ?? `Request failed: ${response.status}`)
  }
  if (response.status === 204) {
    return undefined as T
  }
  return (await response.json()) as T
}

export const api = {
  listDatasets: () => request<DatasetSummary[]>('/api/v1/datasets'),
  getDataset: (datasetId: string) =>
    request<DatasetDetail>(`/api/v1/datasets/${encodeURIComponent(datasetId)}`),
  analyze: (body: AnalyzeRequest) =>
    request<AnalysisResponse>('/api/v1/analyze', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  recommendSampling: (body: { dataset_id: string; sample_size?: number }) =>
    request<SamplingResponse>('/api/v1/sampling/recommend', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  analyzeCombined: (body: { dataset_id: string }) =>
    request<CombinedAnalysisResponse>('/api/v1/combined/analyze', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
}

export interface AgentToolCall {
  call_id: string
  name: string
  arguments: string
  result: string
  ok: boolean
}

export interface AgentMessage {
  message_id: string
  role: string
  content: string
  tool_calls: AgentToolCall[]
  created_at: string
}

export interface AgentSession {
  session_id: string
  title: string
  created_at: string
  updated_at: string
  message_count: number
}

export interface AgentSessionDetail extends AgentSession {
  messages: AgentMessage[]
}

export type AgentStreamEvent =
  | { event: 'token'; data: { text: string } }
  | {
      event: 'tool_call'
      data: { call_id: string; name: string; arguments: string; ok: boolean }
    }
  | { event: 'error'; data: { message: string } }

export async function streamAgentMessage(
  sessionId: string,
  content: string,
  onEvent: (event: AgentStreamEvent) => void,
): Promise<void> {
  const response = await fetch(
    `${API_BASE_URL}/api/v1/agent/sessions/${encodeURIComponent(sessionId)}/messages`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ content }),
    },
  )
  if (!response.ok || !response.body) {
    const body = (await response.json().catch(() => null)) as { detail?: string } | null
    throw new ApiError(response.status, body?.detail ?? `Request failed: ${response.status}`)
  }
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let boundary = buffer.indexOf('\n\n')
    while (boundary >= 0) {
      const chunk = buffer.slice(0, boundary)
      buffer = buffer.slice(boundary + 2)
      const line = chunk.split('\n').find((entry) => entry.startsWith('data: '))
      if (line) {
        onEvent(JSON.parse(line.slice(6)) as AgentStreamEvent)
      }
      boundary = buffer.indexOf('\n\n')
    }
  }
}

export const agentApi = {
  createSession: (title?: string) =>
    request<AgentSession>('/api/v1/agent/sessions', {
      method: 'POST',
      body: JSON.stringify({ title: title ?? null }),
    }),
  listSessions: () => request<AgentSession[]>('/api/v1/agent/sessions'),
  getSession: (sessionId: string) =>
    request<AgentSessionDetail>(`/api/v1/agent/sessions/${encodeURIComponent(sessionId)}`),
  deleteSession: (sessionId: string) =>
    request<void>(`/api/v1/agent/sessions/${encodeURIComponent(sessionId)}`, {
      method: 'DELETE',
    }),
  streamMessage: streamAgentMessage,
}
