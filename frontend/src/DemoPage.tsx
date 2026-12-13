import { useState, type FormEvent } from 'react'
import { useMutation } from '@tanstack/react-query'

import { AnalysisResults } from './components/AnalysisResults'
import { HypothesisVisual } from './components/HypothesisVisual'
import { Icon } from './components/Icon'
import {
  WorkspaceShell,
  type RunStatus,
  type WorkspaceScreen,
} from './components/WorkspaceShell'
import {
  runDemoAnalysis,
  type DemoAnalyzeRequest,
  type Hypothesis,
} from './lib/api'
import { HYPOTHESES, HYPOTHESIS_BY_VALUE } from './lib/hypotheses'

interface FormState {
  generatingHypothesis: Hypothesis
  populationSize: string
  initialCopies: string
  generations: string
  seed: string
  selectionCoefficient: string
  mutationForwardRate: string
  mutationBackwardRate: string
  migrationRate: string
  sourceFrequency: string
  observationGenerations: string
  sampleSize: string
  candidateGenerations: string
  futureSampleSize: string
}

const DEFAULT_FORM: FormState = {
  generatingHypothesis: 'selection',
  populationSize: '50',
  initialCopies: '10',
  generations: '60',
  seed: '0',
  selectionCoefficient: '0.02',
  mutationForwardRate: '0.01',
  mutationBackwardRate: '0.01',
  migrationRate: '0.1',
  sourceFrequency: '0.5',
  observationGenerations: '5, 10, 15, 20, 25, 30, 35, 40',
  sampleSize: '25',
  candidateGenerations: '45, 50, 55, 60',
  futureSampleSize: '25',
}

function parseInteger(value: string, name: string): number {
  if (value.trim() === '') {
    throw new Error(`${name} is required.`)
  }
  const parsed = Number(value)
  if (!Number.isInteger(parsed)) {
    throw new Error(`${name} must be an integer.`)
  }
  return parsed
}

function parseReal(value: string, name: string): number {
  if (value.trim() === '') {
    throw new Error(`${name} is required.`)
  }
  const parsed = Number(value)
  if (!Number.isFinite(parsed)) {
    throw new Error(`${name} must be a finite number.`)
  }
  return parsed
}

function parseIntegerList(value: string, name: string): number[] {
  const parts = value
    .split(',')
    .map((part) => part.trim())
    .filter((part) => part.length > 0)
  if (parts.length === 0) {
    throw new Error(`${name} must contain at least one integer.`)
  }
  return parts.map((part) => {
    const parsed = Number(part)
    if (!Number.isInteger(parsed)) {
      throw new Error(`${name} must contain only integers.`)
    }
    return parsed
  })
}

function previewIntegerList(value: string): number[] | null {
  const parts = value
    .split(',')
    .map((part) => part.trim())
    .filter((part) => part.length > 0)
  if (parts.length === 0) {
    return null
  }
  const parsed = parts.map(Number)
  return parsed.every(Number.isInteger) ? parsed : null
}

function buildRequest(form: FormState): DemoAnalyzeRequest {
  const futureSampleSizeText = form.futureSampleSize.trim()
  return {
    generating_hypothesis: form.generatingHypothesis,
    population_size: parseInteger(form.populationSize, 'Population size'),
    initial_copies: parseInteger(form.initialCopies, 'Initial copies'),
    generations: parseInteger(form.generations, 'Generations'),
    seed: parseInteger(form.seed, 'Seed'),
    selection_coefficient: parseReal(
      form.selectionCoefficient,
      'Selection coefficient',
    ),
    mutation_forward_rate: parseReal(
      form.mutationForwardRate,
      'Forward mutation rate',
    ),
    mutation_backward_rate: parseReal(
      form.mutationBackwardRate,
      'Backward mutation rate',
    ),
    migration_rate: parseReal(form.migrationRate, 'Migration rate'),
    source_frequency: parseReal(form.sourceFrequency, 'Source frequency'),
    observation_generations: parseIntegerList(
      form.observationGenerations,
      'Observation generations',
    ),
    sample_size: parseInteger(form.sampleSize, 'Sample size'),
    candidate_generations: parseIntegerList(
      form.candidateGenerations,
      'Candidate generations',
    ),
    future_sample_size:
      futureSampleSizeText === ''
        ? null
        : parseInteger(futureSampleSizeText, 'Future sample size'),
  }
}

export function DemoPage() {
  const [form, setForm] = useState<FormState>(DEFAULT_FORM)
  const [formError, setFormError] = useState<string | null>(null)
  const [screen, setScreen] = useState<WorkspaceScreen>('configuration')
  const analysis = useMutation({
    mutationFn: runDemoAnalysis,
    retry: false,
    onSuccess: () => setScreen('results'),
  })

  function updateField<K extends keyof FormState>(key: K, value: FormState[K]) {
    setForm((previous) => ({ ...previous, [key]: value }))
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    try {
      const request = buildRequest(form)
      setFormError(null)
      analysis.mutate(request)
    } catch (error) {
      setFormError(error instanceof Error ? error.message : 'Invalid input.')
    }
  }

  function handleReset() {
    setForm(DEFAULT_FORM)
    setFormError(null)
  }

  const result = analysis.data
  const errorMessage =
    formError ?? (analysis.error instanceof Error ? analysis.error.message : null)
  const runStatus: RunStatus = analysis.isPending
    ? 'Running'
    : result
      ? 'Complete'
      : 'Not started'
  const seed = String(result?.run_metadata.seed ?? form.seed)
  const populationSize = String(
    result?.input.population_size ?? form.populationSize,
  )
  const provenance = result?.provenance ?? 'synthetic'
  const title =
    screen === 'configuration'
      ? 'Simulation configuration'
      : 'Analysis results & interpretation'
  const description =
    screen === 'configuration'
      ? 'Specify the generating evolutionary hypothesis, population parameters, and binomial observation schedule for adaptive resistance surveillance.'
      : 'Bayesian model comparison, allele-frequency trajectory inference, and adaptive sampling recommendations.'

  return (
    <WorkspaceShell
      screen={screen}
      onScreenChange={setScreen}
      title={title}
      description={description}
      runStatus={runStatus}
      provenance={provenance}
      seed={seed}
      populationSize={populationSize}
    >
      {screen === 'configuration' ? (
        <ConfigurationScreen
          form={form}
          errorMessage={errorMessage}
          isPending={analysis.isPending}
          onSubmit={handleSubmit}
          onReset={handleReset}
          onFieldChange={updateField}
        />
      ) : result ? (
        <AnalysisResults result={result} onEditConfig={() => setScreen('configuration')} />
      ) : (
        <ResultsEmptyState
          isPending={analysis.isPending}
          onConfigure={() => setScreen('configuration')}
        />
      )}
    </WorkspaceShell>
  )
}

interface ConfigurationScreenProps {
  form: FormState
  errorMessage: string | null
  isPending: boolean
  onSubmit: (event: FormEvent<HTMLFormElement>) => void
  onReset: () => void
  onFieldChange: <K extends keyof FormState>(key: K, value: FormState[K]) => void
}

function ConfigurationScreen({
  form,
  errorMessage,
  isPending,
  onSubmit,
  onReset,
  onFieldChange,
}: ConfigurationScreenProps) {
  const hypothesis = HYPOTHESIS_BY_VALUE[form.generatingHypothesis]
  const observedPreview = previewIntegerList(form.observationGenerations)
  const candidatePreview = previewIntegerList(form.candidateGenerations)

  return (
    <form className="config-stack" onSubmit={onSubmit} noValidate>
      <section className="config-section" aria-labelledby="hypothesis-heading">
        <header className="section-heading">
          <h2 id="hypothesis-heading">Generating hypothesis</h2>
          <p>
            Select the underlying evolutionary mechanism used to simulate
            allele-frequency trajectories for model comparison.
          </p>
        </header>

        <div className="hypothesis-grid">
          {HYPOTHESES.map((item) => {
            const isSelected = item.value === form.generatingHypothesis
            return (
              <button
                key={item.value}
                type="button"
                className={`hypothesis-card${isSelected ? ' is-selected' : ''}`}
                aria-pressed={isSelected}
                onClick={() => onFieldChange('generatingHypothesis', item.value)}
              >
                <span className="hypothesis-card__header">
                  <span className="hypothesis-card__name">{item.name}</span>
                  <span
                    className={`hypothesis-card__code${
                      isSelected ? ' is-selected' : ''
                    }`}
                  >
                    {item.code}
                  </span>
                </span>
                <HypothesisVisual hypothesis={item.value} />
                <span className="hypothesis-card__description">
                  {item.description}
                </span>
              </button>
            )
          })}
        </div>
      </section>

      <div className="parameter-grid">
        <article className="panel">
          <header className="panel__header">
            <h2>Population &amp; simulation horizon</h2>
            <p>Core Wright-Fisher demographic parameters and deterministic seed.</p>
          </header>

          <div className="field-grid field-grid--two">
            <label className="field">
              <span className="field__label">Population size (Nₑ)</span>
              <input
                type="number"
                min={1}
                max={100}
                value={form.populationSize}
                onChange={(event) =>
                  onFieldChange('populationSize', event.target.value)
                }
              />
              <span className="field__hint">Effective haploid population size</span>
            </label>

            <label className="field">
              <span className="field__label">Initial allele copies (i₀)</span>
              <input
                type="number"
                min={0}
                max={100}
                value={form.initialCopies}
                onChange={(event) =>
                  onFieldChange('initialCopies', event.target.value)
                }
              />
              <span className="field__hint">
                Initial frequency is derived by the backend from p₀ = i₀ / N
              </span>
            </label>

            <label className="field">
              <span className="field__label">Total generations (T)</span>
              <input
                type="number"
                min={1}
                max={120}
                value={form.generations}
                onChange={(event) => onFieldChange('generations', event.target.value)}
              />
              <span className="field__hint">Discrete surveillance window</span>
            </label>

            <label className="field">
              <span className="field__label">Random seed</span>
              <span className="field__input-with-icon">
                <Icon name="casino" className="field__icon" />
                <input
                  type="number"
                  min={0}
                  value={form.seed}
                  onChange={(event) => onFieldChange('seed', event.target.value)}
                />
              </span>
              <span className="field__hint">Fixed PRNG seed for reproducibility</span>
            </label>
          </div>
        </article>

        <article className="panel conditional-panel">
          <header className="panel__header panel__header--row">
            <div>
              <h2>Conditional parameters</h2>
              <p>
                Parameters active for {hypothesis.name} ({hypothesis.code})
              </p>
            </div>
            <span className="chip chip--teal">
              {hypothesis.code} · {hypothesis.shortName}
            </span>
          </header>

          <div className="field-stack">
            {form.generatingHypothesis === 'selection' && (
              <label className="field">
                <span className="field__label">Selection coefficient (s)</span>
                <input
                  type="number"
                  step="any"
                  value={form.selectionCoefficient}
                  onChange={(event) =>
                    onFieldChange('selectionCoefficient', event.target.value)
                  }
                />
                <span className="field__hint">
                  Relative fitness advantage per generation (s &gt; 0)
                </span>
              </label>
            )}

            {form.generatingHypothesis === 'mutation' && (
              <>
                <label className="field">
                  <span className="field__label">Forward mutation rate (u)</span>
                  <input
                    type="number"
                    step="any"
                    min={0}
                    max={1}
                    value={form.mutationForwardRate}
                    onChange={(event) =>
                      onFieldChange('mutationForwardRate', event.target.value)
                    }
                  />
                  <span className="field__hint">
                    Wild-type to resistant variant per generation
                  </span>
                </label>
                <label className="field">
                  <span className="field__label">Backward mutation rate (v)</span>
                  <input
                    type="number"
                    step="any"
                    min={0}
                    max={1}
                    value={form.mutationBackwardRate}
                    onChange={(event) =>
                      onFieldChange('mutationBackwardRate', event.target.value)
                    }
                  />
                  <span className="field__hint">Reversion rate per generation</span>
                </label>
              </>
            )}

            {form.generatingHypothesis === 'migration' && (
              <>
                <label className="field">
                  <span className="field__label">Migration rate (m)</span>
                  <input
                    type="number"
                    step="any"
                    min={0}
                    max={1}
                    value={form.migrationRate}
                    onChange={(event) =>
                      onFieldChange('migrationRate', event.target.value)
                    }
                  />
                  <span className="field__hint">
                    Fraction of population replaced each generation
                  </span>
                </label>
                <label className="field">
                  <span className="field__label">Source frequency (q)</span>
                  <input
                    type="number"
                    step="any"
                    min={0}
                    max={1}
                    value={form.sourceFrequency}
                    onChange={(event) =>
                      onFieldChange('sourceFrequency', event.target.value)
                    }
                  />
                  <span className="field__hint">
                    Resistant allele frequency in the external reservoir
                  </span>
                </label>
              </>
            )}

            {form.generatingHypothesis === 'drift' && (
              <div className="info-box">
                <span className="info-box__label">Zero-parameter neutral baseline</span>
                <p>
                  Genetic drift fixes the directional parameters at zero.
                  Allele-frequency variance is governed by effective population size
                  and Wright-Fisher sampling.
                </p>
              </div>
            )}

            <div className="info-box info-box--muted">
              <span className="info-box__label">Inference priors</span>
              <p>
                Fixed model-family weights and within-family parameter grids are reported
                with the analysis results.
              </p>
            </div>
          </div>
        </article>
      </div>

      <article className="panel schedule-panel">
        <header className="panel__header panel__header--row">
          <div>
            <h2>Observation schedule &amp; sample sizes</h2>
            <p>
              Scheduled surveillance timepoints and candidate future generations for EIG
              evaluation.
            </p>
          </div>
          <span className="chip chip--teal">
            {observedPreview ? observedPreview.length : '—'} scheduled ·{' '}
            {candidatePreview ? candidatePreview.length : '—'} candidate
          </span>
        </header>

        <div className="field-grid field-grid--schedule">
          <label className="field field--wide">
            <span className="field__label">
              Observation generations (comma separated, max 25)
            </span>
            <input
              value={form.observationGenerations}
              onChange={(event) =>
                onFieldChange('observationGenerations', event.target.value)
              }
            />
            <span className="field__hint">Example: 5, 10, 15, 20</span>
          </label>

          <label className="field">
            <span className="field__label">Sample size per observation</span>
            <input
              type="number"
              min={1}
              max={100}
              value={form.sampleSize}
              onChange={(event) => onFieldChange('sampleSize', event.target.value)}
            />
          </label>

          <label className="field field--wide">
            <span className="field__label">
              Candidate future times (comma separated, max 8)
            </span>
            <input
              value={form.candidateGenerations}
              onChange={(event) =>
                onFieldChange('candidateGenerations', event.target.value)
              }
            />
          </label>

          <label className="field">
            <span className="field__label">Future sample size</span>
            <input
              type="number"
              min={1}
              max={100}
              value={form.futureSampleSize}
              onChange={(event) =>
                onFieldChange('futureSampleSize', event.target.value)
              }
            />
            <span className="field__hint">Leave blank to use the API default</span>
          </label>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th scope="col">Timepoint</th>
                <th scope="col" className="is-numeric">
                  Generation
                </th>
                <th scope="col" className="is-numeric">
                  Sample size
                </th>
                <th scope="col">Status</th>
              </tr>
            </thead>
            <tbody>
              {observedPreview && observedPreview.length > 0 ? (
                observedPreview.map((generation, index) => (
                  <tr key={`${generation}-${index}`}>
                    <td>Scheduled sample {index + 1}</td>
                    <td className="is-numeric mono">{generation}</td>
                    <td className="is-numeric mono">{form.sampleSize || '—'}</td>
                    <td>
                      <span className="tag tag--teal">Scheduled</span>
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={4} className="empty-cell">
                    Enter comma-separated integer generations to preview the schedule.
                  </td>
                </tr>
              )}
              {candidatePreview && candidatePreview.length > 0 && (
                <tr className="candidate-row">
                  <td>Candidate EIG grid</td>
                  <td className="is-numeric mono">{candidatePreview.join(', ')}</td>
                  <td className="is-numeric mono">
                    {form.futureSampleSize || 'Default'}
                  </td>
                  <td>
                    <span className="tag tag--amber">Candidate window</span>
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        <footer className="schedule-footer">
          <p>
            Next step: evaluate Bayesian model evidence across M1–M4 and rank future
            sampling times by expected information gain.
          </p>
          <div className="schedule-actions">
            <button
              type="button"
              className="button button--secondary"
              onClick={onReset}
            >
              <Icon name="refresh" />
              Reset defaults
            </button>
            <button type="submit" className="button button--primary" disabled={isPending}>
              <Icon name="play" />
              {isPending ? 'Running analysis…' : 'Run surveillance analysis'}
            </button>
          </div>
        </footer>

        <p className="backend-note">
          All scientific quantities are computed by the analysis backend.
        </p>

        {errorMessage && (
          <p className="error" role="alert">
            {errorMessage}
          </p>
        )}
      </article>
    </form>
  )
}

function ResultsEmptyState({
  isPending,
  onConfigure,
}: {
  isPending: boolean
  onConfigure: () => void
}) {
  return (
    <article className="panel empty-state">
      <span className="empty-state__icon" aria-hidden="true">
        <Icon name={isPending ? 'spark' : 'monitoring'} />
      </span>
      <h2>{isPending ? 'Analysis in progress' : 'No analysis results yet'}</h2>
      <p>
        {isPending
          ? 'The backend is evaluating model evidence and expected information gain.'
          : 'Configure the simulation and run the surveillance analysis to populate this screen with backend-computed results.'}
      </p>
      <button type="button" className="button button--primary" onClick={onConfigure}>
        <Icon name="tune" />
        {isPending ? 'View configuration' : 'Go to configuration'}
      </button>
    </article>
  )
}
