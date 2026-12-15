import { useMutation, useQuery } from '@tanstack/react-query'
import { useState } from 'react'

import { HypothesisVisual } from './components/HypothesisVisual'
import { AgentChat } from './components/AgentChat'
import { ProvenanceBadge } from './components/ProvenanceBadge'
import { WorkspaceShell } from './components/WorkspaceShell'
import type { WorkspaceScreen } from './components/WorkspaceShell'
import type {
  AnalysisResponse,
  CombinedAnalysisResponse,
  DatasetDetail,
  DatasetSummary,
  SamplingResponse,
} from './lib/api'
import { api } from './lib/api'
import { HYPOTHESIS_BY_VALUE } from './lib/hypotheses'

function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`
}

function formatNumber(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(3)
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export function Workspace() {
  const [screen, setScreen] = useState<WorkspaceScreen>('datasets')
  const [selectedId, setSelectedId] = useState<string | null>(null)

  const datasets = useQuery({ queryKey: ['datasets'], queryFn: api.listDatasets })
  const selected: DatasetSummary | null =
    datasets.data?.find((dataset) => dataset.dataset_id === selectedId) ??
    datasets.data?.[0] ??
    null
  const detail = useQuery({
    queryKey: ['dataset', selected?.dataset_id],
    queryFn: async () => {
      if (!selected) throw new Error('no dataset selected')
      return api.getDataset(selected.dataset_id)
    },
    enabled: selected !== null,
  })

  const analysis = useMutation({
    mutationFn: (datasetId: string) => api.analyze({ dataset_id: datasetId }),
  })
  const sampling = useMutation({
    mutationFn: (datasetId: string) => api.recommendSampling({ dataset_id: datasetId }),
  })
  const combined = useMutation({
    mutationFn: (datasetId: string) => api.analyzeCombined({ dataset_id: datasetId }),
  })

  const runStatus = analysis.isPending
    ? 'Running'
    : analysis.data
      ? 'Complete'
      : 'Not started'

  const openAnalysis = (datasetId: string) => {
    setSelectedId(datasetId)
    setScreen('analysis')
  }

  return (
    <WorkspaceShell
      screen={screen}
      onScreenChange={setScreen}
      title={screen === 'datasets' ? 'Curated datasets' : 'Analysis results'}
      description={
        screen === 'datasets'
          ? 'Every dataset is provenance-labelled, checksum-verified, and either measured or simulated. Choose one to analyze.'
          : 'Posterior model comparison, identifiability diagnostics, and sampling recommendations computed in the backend.'
      }
      runStatus={runStatus}
      provenance={selected?.provenance ?? 'synthetic'}
      seed={analysis.data?.seed != null ? String(analysis.data.seed) : ''}
      populationSize={selected ? String(selected.allele_copy_count) : ''}
      rightPanel={<AgentChat />}
    >
      {datasets.isError && (
        <section className="panel panel--error">
          <h2 className="panel__title">Cannot reach the EvoProbe API</h2>
          <p>{errorMessage(datasets.error)}</p>
          <p className="panel__hint">
            Start the backend with <code>uv run uvicorn evoprobe.api.main:app</code>.
          </p>
        </section>
      )}

      {screen === 'datasets' && (
        <DatasetBrowser
          datasets={datasets.data ?? []}
          selected={selected}
          loading={datasets.isLoading}
          onSelect={setSelectedId}
          onAnalyze={openAnalysis}
        />
      )}
      {screen === 'analysis' && (
        <ResultsPanel
          detail={detail.data ?? null}
          analysis={analysis.data ?? null}
          sampling={sampling.data ?? null}
          combined={combined.data ?? null}
          analysisError={analysis.error}
          samplingError={sampling.error}
          combinedError={combined.error}
          analysisPending={analysis.isPending}
          samplingPending={sampling.isPending}
          combinedPending={combined.isPending}
          onRunAnalysis={() => selected && analysis.mutate(selected.dataset_id)}
          onRunSampling={() => selected && sampling.mutate(selected.dataset_id)}
          onRunCombined={() => selected && combined.mutate(selected.dataset_id)}
        />
      )}
    </WorkspaceShell>
  )
}

function DatasetBrowser({
  datasets,
  selected,
  loading,
  onSelect,
  onAnalyze,
}: {
  datasets: DatasetSummary[]
  selected: DatasetSummary | null
  loading: boolean
  onSelect: (datasetId: string) => void
  onAnalyze: (datasetId: string) => void
}) {
  if (loading) {
    return <section className="panel">Loading datasets…</section>
  }
  if (datasets.length === 0) {
    return <section className="panel">No datasets are registered.</section>
  }
  return (
    <div className="dataset-list">
      {datasets.map((dataset) => (
        <article
          key={dataset.dataset_id}
          className={`dataset-card${dataset.dataset_id === selected?.dataset_id ? ' is-selected' : ''}`}
        >
          <div className="dataset-card__head">
            <div>
              <h2 className="dataset-card__name">{dataset.name}</h2>
              <p className="dataset-card__id">{dataset.dataset_id}</p>
            </div>
            <ProvenanceBadge provenance={dataset.provenance} />
          </div>
          <p className="dataset-card__description">{dataset.description}</p>
          <dl className="dataset-card__stats">
            <div>
              <dt>Organism</dt>
              <dd>{dataset.organism}</dd>
            </div>
            <div>
              <dt>Allele copies M</dt>
              <dd>{dataset.allele_copy_count}</dd>
            </div>
            <div>
              <dt>Groups</dt>
              <dd>{dataset.group_count}</dd>
            </div>
            <div>
              <dt>Observations</dt>
              <dd>{dataset.observation_count}</dd>
            </div>
            <div>
              <dt>Generations</dt>
              <dd>
                {dataset.first_generation}–{dataset.last_generation}
              </dd>
            </div>
            <div>
              <dt>Ground truth</dt>
              <dd>{dataset.has_ground_truth ? 'available for scoring' : 'not available'}</dd>
            </div>
          </dl>
          <div className="dataset-card__actions">
            <button type="button" className="button" onClick={() => onSelect(dataset.dataset_id)}>
              Inspect
            </button>
            <button
              type="button"
              className="button button--primary"
              onClick={() => onAnalyze(dataset.dataset_id)}
            >
              Analyze
            </button>
          </div>
        </article>
      ))}
    </div>
  )
}

function ResultsPanel({
  detail,
  analysis,
  sampling,
  combined,
  analysisError,
  samplingError,
  combinedError,
  analysisPending,
  samplingPending,
  combinedPending,
  onRunAnalysis,
  onRunSampling,
  onRunCombined,
}: {
  detail: DatasetDetail | null
  analysis: AnalysisResponse | null
  sampling: SamplingResponse | null
  combined: CombinedAnalysisResponse | null
  analysisError: unknown
  samplingError: unknown
  combinedError: unknown
  analysisPending: boolean
  samplingPending: boolean
  combinedPending: boolean
  onRunAnalysis: () => void
  onRunSampling: () => void
  onRunCombined: () => void
}) {
  if (!detail) {
    return <section className="panel">Select a dataset to see its analysis.</section>
  }
  return (
    <div className="results">
      <section className="panel">
        <div className="panel__head">
          <div>
            <h2 className="panel__title">{detail.name}</h2>
            <p className="panel__hint">
              {detail.organism} · ploidy {detail.ploidy} · modeled M = {detail.allele_copy_count}
              {detail.group_count > 1 ? ` · ${detail.group_count} groups` : ''}
            </p>
          </div>
          <ProvenanceBadge provenance={detail.provenance} />
        </div>
        <dl className="meta-grid">
          <div>
            <dt>Source</dt>
            <dd>{detail.source || '—'}</dd>
          </div>
          <div>
            <dt>License</dt>
            <dd>{detail.license || '—'}</dd>
          </div>
          <div>
            <dt>Version</dt>
            <dd>{detail.version || '—'}</dd>
          </div>
          <div>
            <dt>Access date</dt>
            <dd>{detail.access_date || '—'}</dd>
          </div>
          <div>
            <dt>Generation unit</dt>
            <dd>{detail.generation_unit}</dd>
          </div>
          <div>
            <dt>Candidate times</dt>
            <dd>{detail.candidate_generations.join(', ') || 'none'}</dd>
          </div>
        </dl>
        {detail.notes.length > 0 && (
          <ul className="note-list">
            {detail.notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        )}
      </section>

      <section className="panel">
        <div className="panel__head">
          <h2 className="panel__title">Family model comparison</h2>
          <div className="panel__actions">
            <button
              type="button"
              className="button button--primary"
              onClick={onRunAnalysis}
              disabled={analysisPending}
            >
              {analysisPending ? 'Running…' : 'Run analysis'}
            </button>
          </div>
        </div>
        {analysisError != null && <p className="panel--error">{errorMessage(analysisError)}</p>}
        {analysis && <AnalysisResults analysis={analysis} />}
        {!analysis && analysisError == null && (
          <p className="panel__hint">
            Compares drift, selection, mutation, and migration under fixed grids and
            reports identifiability diagnostics.
          </p>
        )}
      </section>

      <section className="panel">
        <div className="panel__head">
          <h2 className="panel__title">Next sampling time</h2>
          <div className="panel__actions">
            <button
              type="button"
              className="button"
              onClick={onRunSampling}
              disabled={samplingPending}
            >
              {samplingPending ? 'Computing…' : 'Recommend'}
            </button>
          </div>
        </div>
        {samplingError != null && <p className="panel--error">{errorMessage(samplingError)}</p>}
        {sampling ? (
          <SamplingResults sampling={sampling} />
        ) : (
          samplingError == null && (
            <p className="panel__hint">
              Exact expected information gain over the dataset&apos;s candidate times
              (flat datasets only).
            </p>
          )
        )}
      </section>

      <section className="panel">
        <div className="panel__head">
          <h2 className="panel__title">Combined mechanism posterior</h2>
          <div className="panel__actions">
            <button
              type="button"
              className="button"
              onClick={onRunCombined}
              disabled={combinedPending}
            >
              {combinedPending ? 'Computing…' : 'Run combined'}
            </button>
          </div>
        </div>
        {combinedError != null && <p className="panel--error">{errorMessage(combinedError)}</p>}
        {combined && <CombinedResults combined={combined} />}
        {!combined && combinedError == null && (
          <p className="panel__hint">
            Mutation → migration → selection → drift in one kernel (flat datasets only).
          </p>
        )}
      </section>

      <ObservationsTable detail={detail} />
    </div>
  )
}

function AnalysisResults({ analysis }: { analysis: AnalysisResponse }) {
  const comparison = [...analysis.comparison].sort((a, b) => b.posterior - a.posterior)
  return (
    <div className="analysis">
      <div className="posterior-list">
        {comparison.map((entry) => (
          <div key={entry.hypothesis} className="posterior-row">
            <HypothesisVisual hypothesis={entry.hypothesis} />
            <span className="posterior-row__label">
              {HYPOTHESIS_BY_VALUE[entry.hypothesis].name}
            </span>
            <span className="posterior-row__track">
              <span
                className={`posterior-row__fill posterior-row__fill--${entry.hypothesis}`}
                style={{ width: `${Math.max(entry.posterior * 100, 0.5)}%` }}
              />
            </span>
            <span className="posterior-row__value">{formatPercent(entry.posterior)}</span>
          </div>
        ))}
      </div>

      <dl className="diagnostic-grid">
        <div>
          <dt>Max posterior</dt>
          <dd>{formatPercent(analysis.diagnostics.max_posterior)}</dd>
        </div>
        <div>
          <dt>Effective models</dt>
          <dd>{formatNumber(analysis.diagnostics.effective_models)}</dd>
        </div>
        <div>
          <dt>Top-two log BF</dt>
          <dd>{formatNumber(analysis.diagnostics.top_two_log_bayes_factor)}</dd>
        </div>
        <div>
          <dt>Entropy (nats)</dt>
          <dd>{formatNumber(analysis.diagnostics.entropy_nats)}</dd>
        </div>
        <div>
          <dt>Model</dt>
          <dd>{analysis.model_version}</dd>
        </div>
        <div>
          <dt>Scale</dt>
          <dd>{analysis.parameter_scale}</dd>
        </div>
      </dl>

      <WarningList warnings={analysis.warnings} />

      <details className="details">
        <summary>Parameter weights per family</summary>
        {analysis.comparison.map((family) => (
          <div key={family.hypothesis} className="parameter-block">
            <h3>
              {family.hypothesis} · log evidence {formatNumber(family.log_evidence)}
            </h3>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Parameters</th>
                  <th>Conditional posterior</th>
                </tr>
              </thead>
              <tbody>
                {[...family.parameter_posteriors]
                  .sort((a, b) => b.posterior - a.posterior)
                  .slice(0, 4)
                  .map((entry) => (
                    <tr key={entry.parameters.join(',')}>
                      <td>{entry.parameters.map(formatNumber).join(', ') || 'none'}</td>
                      <td>{formatPercent(entry.posterior)}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        ))}
      </details>
    </div>
  )
}

function SamplingResults({ sampling }: { sampling: SamplingResponse }) {
  const best = Math.max(...sampling.candidates.map((candidate) => candidate.eig), 0)
  return (
    <div className="analysis">
      <p className="sampling-headline">
        Recommended generation <strong>{sampling.recommended_generation}</strong> with an
        expected information gain of{' '}
        <strong>
          {formatNumber(
            sampling.candidates.find(
              (candidate) => candidate.generation === sampling.recommended_generation,
            )?.eig ?? 0,
          )}
        </strong>{' '}
        nats (sample size {sampling.sample_size}).
      </p>
      <div className="eig-list">
        {sampling.candidates.map((candidate) => (
          <div key={candidate.generation} className="eig-row">
            <span>gen {candidate.generation}</span>
            <span className="eig-row__track">
              <span
                className="eig-row__fill"
                style={{
                  width: `${best > 0 ? Math.max((candidate.eig / best) * 100, 0.5) : 0}%`,
                }}
              />
            </span>
            <span>{formatNumber(candidate.eig)}</span>
          </div>
        ))}
      </div>
      {sampling.warnings.length > 0 && <WarningList warnings={sampling.warnings} />}
    </div>
  )
}

function CombinedResults({ combined }: { combined: CombinedAnalysisResponse }) {
  return (
    <div className="analysis">
      <div className="posterior-list">
        {Object.entries(combined.mechanism_probabilities).map(([mechanism, probability]) => (
          <div key={mechanism} className="posterior-row">
            <span className="posterior-row__label">{mechanism}</span>
            <span className="posterior-row__track">
              <span
                className="posterior-row__fill posterior-row__fill--combined"
                style={{ width: `${Math.max(probability * 100, 0.5)}%` }}
              />
            </span>
            <span className="posterior-row__value">{formatPercent(probability)}</span>
          </div>
        ))}
        <div className="posterior-row">
          <span className="posterior-row__label">all inactive</span>
          <span className="posterior-row__track">
            <span
              className="posterior-row__fill posterior-row__fill--combined"
              style={{ width: `${Math.max(combined.all_off_posterior * 100, 0.5)}%` }}
            />
          </span>
          <span className="posterior-row__value">
            {formatPercent(combined.all_off_posterior)}
          </span>
        </div>
      </div>
      <dl className="diagnostic-grid">
        <div>
          <dt>Max posterior</dt>
          <dd>{formatPercent(combined.max_posterior)}</dd>
        </div>
        <div>
          <dt>Effective parameterizations</dt>
          <dd>{formatNumber(combined.effective_parameterizations)}</dd>
        </div>
        <div>
          <dt>Entropy (nats)</dt>
          <dd>{formatNumber(combined.entropy_nats)}</dd>
        </div>
        <div>
          <dt>Groups</dt>
          <dd>{combined.groups}</dd>
        </div>
      </dl>
      <WarningList warnings={combined.warnings} />
    </div>
  )
}

function WarningList({ warnings }: { warnings: string[] }) {
  if (warnings.length === 0) {
    return null
  }
  return (
    <ul className="warning-list">
      {warnings.map((warning) => (
        <li key={warning}>{warning}</li>
      ))}
    </ul>
  )
}

function ObservationsTable({ detail }: { detail: DatasetDetail }) {
  return (
    <section className="panel">
      <h2 className="panel__title">Observations</h2>
      {Object.keys(detail.group_baselines).length > 0 && (
        <details className="details">
          <summary>Per-group baselines (analysis-window starts)</summary>
          <table className="data-table">
            <thead>
              <tr>
                <th>Group</th>
                <th>Generation</th>
                <th>Focal</th>
                <th>Sample</th>
                <th>Frequency</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(detail.group_baselines).map(([group, baseline]) => (
                <tr key={group}>
                  <td>{group}</td>
                  <td>{baseline.generation}</td>
                  <td>{baseline.focal_count}</td>
                  <td>{baseline.sample_size}</td>
                  <td>
                    {formatPercent(baseline.focal_count / Math.max(baseline.sample_size, 1))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>
      )}
      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              <th>Group</th>
              <th>Generation</th>
              <th>Focal</th>
              <th>Sample</th>
              <th>Frequency</th>
            </tr>
          </thead>
          <tbody>
            {detail.observations.map((observation) => (
              <tr key={`${observation.group}-${observation.generation}`}>
                <td>{observation.group}</td>
                <td>{observation.generation}</td>
                <td>{observation.focal_count}</td>
                <td>{observation.sample_size}</td>
                <td>{formatPercent(observation.focal_count / observation.sample_size)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
