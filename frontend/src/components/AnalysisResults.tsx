import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import type { DemoAnalysis, ModelComparisonEntry } from '../lib/api'
import { HYPOTHESIS_BY_VALUE } from '../lib/hypotheses'
import { Icon } from './Icon'

const GENERIC_SIMULATION_DISCLOSURE =
  'This is a synthetic demonstration, not biological validation.'

const BAR_COLORS = ['#20D6C2', '#22D3EE', '#CBD5E1', '#64748B']

const TOOLTIP_STYLE = {
  backgroundColor: '#0B1C33',
  border: '1px solid #224166',
  borderRadius: 8,
  color: '#F8FAFC',
  fontSize: 12,
}

const AXIS_TICK = {
  fill: '#CBD5E1',
  fontSize: 11,
  fontFamily: '"Spline Sans Mono", monospace',
}

interface AnalysisResultsProps {
  result: DemoAnalysis
  onEditConfig: () => void
}

export function AnalysisResults({ result, onEditConfig }: AnalysisResultsProps) {
  const trajectoryData = [...result.latent_trajectory]
    .sort((left, right) => left.generation - right.generation)
    .map((point) => ({
      generation: point.generation,
      latent_frequency: point.focal_frequency,
    }))
  const observationData = [...result.observations]
    .sort((left, right) => left.generation - right.generation)
    .map((observation) => ({
      generation: observation.generation,
      observed_frequency: observation.observed_frequency,
    }))
  const posteriorData = [...result.model_comparison]
    .sort((left, right) => right.posterior - left.posterior)
    .map((entry, index) => mapPosteriorEntry(entry, index))
  const leadingModel = posteriorData[0]
  const runnerUpModel = posteriorData[1]
  const scientificAssumptions = result.assumptions.filter(
    (assumption) => assumption !== GENERIC_SIMULATION_DISCLOSURE,
  )
  const futureSampleSize =
    result.input.future_sample_size === null
      ? 'Default sample size'
      : `Candidate sample n = ${result.input.future_sample_size}`
  const hasRecommendationTie =
    result.recommendation.tied_for_maximum ||
    result.recommendation.near_tied_for_maximum
  const maxGeneration = Math.max(
    result.input.generations,
    ...trajectoryData.map((point) => point.generation),
  )
  const generationTicks = buildGenerationTicks(maxGeneration)
  const posteriorReading = buildPosteriorReading(leadingModel, runnerUpModel)
  const eigReading = buildEigReading(result, hasRecommendationTie)
  const adaptiveFlow = [
    {
      label: 'Current observations',
      value: `${result.observations.length} ${
        result.observations.length === 1 ? 'sample' : 'samples'
      }`,
    },
    {
      label: 'Compare hypotheses',
      value: `${posteriorData.length} models`,
    },
    {
      label: 'Choose next sample',
      value: `Generation ${result.recommendation.generation}`,
    },
    {
      label: 'Update evidence',
      value: `${result.recommendation.eig.toFixed(6)} bits`,
    },
  ]

  return (
    <div className="results-stack">
      <section className="kpi-grid" aria-label="Key surveillance metrics">
        <article className="kpi-card kpi-card--recommendation">
          <div className="kpi-card__top">
            <span className="kpi-card__label kpi-card__label--amber">
              Recommended next sampling
            </span>
            <span className="chip chip--amber">EIG maximum</span>
          </div>
          <div className="kpi-card__value-row">
            <span className="kpi-card__value kpi-card__value--amber">
              Gen {result.recommendation.generation}
            </span>
          </div>
          <p className="kpi-card__note">{result.recommendation.note}</p>
        </article>

        <article className="kpi-card">
          <div className="kpi-card__top">
            <span className="kpi-card__label">Expected information gain</span>
            <span className="kpi-card__meta">{futureSampleSize}</span>
          </div>
          <div className="kpi-card__value-row">
            <span className="kpi-card__value">
              {result.recommendation.eig.toFixed(6)}
            </span>
            <span className="kpi-card__unit">bits</span>
          </div>
          <p className="kpi-card__note">
            Unclamped finite-precision estimate returned by the backend.
          </p>
        </article>

        <article className="kpi-card">
          <div className="kpi-card__top">
            <span className="kpi-card__label">Leading posterior model</span>
            {leadingModel && (
              <span className="chip chip--teal">
                {leadingModel.code} · {leadingModel.shortName}
              </span>
            )}
          </div>
          <div className="kpi-card__value-row">
            <span className="kpi-card__value kpi-card__value--teal">
              {leadingModel ? leadingModel.posterior.toFixed(3) : '—'}
            </span>
          </div>
          <p className="kpi-card__note">
            Posterior probability mass across {result.observations.length} observed{' '}
            {result.observations.length === 1 ? 'sample' : 'samples'}.
          </p>
        </article>
      </section>

      {hasRecommendationTie && (
        <p className="inline-warning" role="status">
          Tie or near-tie flags are active for the EIG maximum. The recommendation is
          not decisive under the configured tolerance.
        </p>
      )}

      <section
        className="results-explainer"
        aria-labelledby="results-meaning-heading"
      >
        <header className="results-explainer__header">
          <span className="results-explainer__eyebrow">Evidence readout</span>
          <h2 id="results-meaning-heading">What do these results mean?</h2>
          <p>
            A plain-language reading of the returned posterior probabilities and
            expected information gain. The numerical outputs remain authoritative.
          </p>
        </header>

        <div className="results-explainer__grid">
          <article className="results-explainer__card">
            <div className="results-explainer__card-header">
              <h3>Hypothesis support</h3>
              <span className="chip chip--teal">{posteriorReading.label}</span>
            </div>
            <p>{posteriorReading.text}</p>
            <div className="posterior-rail" aria-hidden="true">
              {posteriorData.map((entry) => (
                <span
                  key={entry.hypothesis}
                  style={{
                    width: `${entry.posterior * 100}%`,
                    backgroundColor: entry.color,
                  }}
                />
              ))}
            </div>
            <p className="results-explainer__note">
              Descriptive reading of returned posterior mass. Model comparison remains
              conditional on the configured priors, parameter grids, observation model,
              and diagnostics.
            </p>
          </article>

          <article className="results-explainer__card results-explainer__card--next">
            <div className="results-explainer__card-header">
              <h3>Adaptive next sample</h3>
              <span className="chip chip--amber">EIG maximum</span>
            </div>
            <div className="next-sample-highlight">
              <span className="next-sample-highlight__generation">
                Gen {result.recommendation.generation}
              </span>
              <span className="next-sample-highlight__eig">
                {result.recommendation.eig.toFixed(6)} bits
              </span>
            </div>
            <p>{eigReading}</p>
          </article>
        </div>

        <ol className="adaptive-flow" aria-label="Adaptive surveillance sequence">
          {adaptiveFlow.map((step, index) => (
            <li key={step.label}>
              <span className="adaptive-flow__index">{index + 1}</span>
              <span className="adaptive-flow__copy">
                <strong>{step.label}</strong>
                <span>{step.value}</span>
              </span>
            </li>
          ))}
        </ol>
      </section>

      <article className="panel chart-card">
        <header className="chart-card__header">
          <div>
            <h2>Allele-frequency trajectory &amp; observed samples</h2>
            <p>
              Latent resistance allele-frequency trajectory and observed binomial sample
              proportions. No credible band is shown because the API does not return one.
            </p>
          </div>
          <div className="chart-legend" aria-label="Trajectory legend">
            <span>
              <i className="legend-line" />
              Latent trajectory
            </span>
            <span>
              <i className="legend-dot" />
              Observed sample
            </span>
            <span className="chart-legend__recommended">
              <i className="legend-recommended" />
              Recommended t* = {result.recommendation.generation}
            </span>
          </div>
        </header>

        <div className="chart-frame">
          <ResponsiveContainer width="100%" height={320}>
            <ComposedChart
              data={trajectoryData}
              margin={{ top: 18, right: 28, bottom: 8, left: 0 }}
            >
              <CartesianGrid
                stroke="#1F3B5C"
                strokeDasharray="3 3"
                vertical={false}
              />
              <XAxis
                type="number"
                dataKey="generation"
                domain={[0, maxGeneration]}
                ticks={generationTicks}
                allowDecimals={false}
                stroke="#33567D"
                tick={AXIS_TICK}
                tickLine={false}
                axisLine={{ stroke: '#33567D' }}
              />
              <YAxis
                domain={[0, 1]}
                stroke="#33567D"
                tick={AXIS_TICK}
                tickLine={false}
                axisLine={{ stroke: '#33567D' }}
                width={48}
              />
              <Tooltip
                contentStyle={TOOLTIP_STYLE}
                labelStyle={{ color: '#CBD5E1' }}
                labelFormatter={(label) => `Generation ${label}`}
              />
              <Line
                type="stepAfter"
                dataKey="latent_frequency"
                name="Latent population frequency"
                stroke="#20D6C2"
                strokeWidth={3}
                dot={false}
                isAnimationActive={false}
              />
              <Scatter
                data={observationData}
                dataKey="observed_frequency"
                name="Observed sample frequency"
                fill="#F8FAFC"
                stroke="#20D6C2"
                strokeWidth={2}
                isAnimationActive={false}
              />
              <ReferenceLine
                x={result.recommendation.generation}
                stroke="#F59E0B"
                strokeWidth={2}
                strokeDasharray="6 4"
                label={{
                  value: `t* = ${result.recommendation.generation}`,
                  fill: '#FCD34D',
                  fontSize: 11,
                  position: 'insideTopRight',
                }}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </article>

      <div className="chart-grid">
        <article className="panel chart-card">
          <header className="chart-card__header">
            <div>
              <h2>Bayesian posterior comparison</h2>
              <p>
                Posterior model probabilities P(M | y) across competing evolutionary
                mechanisms.
              </p>
            </div>
          </header>
          <div className="chart-frame chart-frame--compact">
            <ResponsiveContainer width="100%" height={260}>
              <BarChart
                data={posteriorData}
                layout="vertical"
                margin={{ top: 8, right: 26, bottom: 4, left: 8 }}
              >
                <CartesianGrid
                  stroke="#1F3B5C"
                  strokeDasharray="3 3"
                  horizontal={false}
                />
                <XAxis
                  type="number"
                  domain={[0, 1]}
                  stroke="#33567D"
                  tick={AXIS_TICK}
                  tickLine={false}
                  axisLine={{ stroke: '#33567D' }}
                />
                <YAxis
                  type="category"
                  dataKey="shortLabel"
                  stroke="#33567D"
                  tick={AXIS_TICK}
                  tickLine={false}
                  axisLine={{ stroke: '#33567D' }}
                  width={126}
                />
                <Tooltip
                  contentStyle={TOOLTIP_STYLE}
                  labelStyle={{ color: '#CBD5E1' }}
                />
                <Bar dataKey="posterior" name="Posterior probability" radius={4}>
                  {posteriorData.map((entry) => (
                    <Cell key={entry.hypothesis} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </article>

        <article className="panel chart-card">
          <header className="chart-card__header">
            <div>
              <h2>EIG across candidate sampling times</h2>
              <p>
                Expected information gain for a single future sample at each configured
                candidate generation.
              </p>
            </div>
            <span className="chip chip--amber">
              Peak at Gen {result.recommendation.generation}
            </span>
          </header>
          <div className="chart-frame chart-frame--compact">
            <ResponsiveContainer width="100%" height={260}>
              <BarChart
                data={result.eig_candidates}
                margin={{ top: 18, right: 18, bottom: 4, left: 0 }}
              >
                <CartesianGrid
                  stroke="#1F3B5C"
                  strokeDasharray="3 3"
                  vertical={false}
                />
                <XAxis
                  dataKey="generation"
                  stroke="#33567D"
                  tick={AXIS_TICK}
                  tickLine={false}
                  axisLine={{ stroke: '#33567D' }}
                  tickFormatter={(value) => `Gen ${value}`}
                />
                <YAxis
                  stroke="#33567D"
                  tick={AXIS_TICK}
                  tickLine={false}
                  axisLine={{ stroke: '#33567D' }}
                  width={48}
                />
                <Tooltip
                  contentStyle={TOOLTIP_STYLE}
                  labelStyle={{ color: '#CBD5E1' }}
                />
                <Bar dataKey="eig" name="EIG (bits)" radius={[4, 4, 0, 0]}>
                  {result.eig_candidates.map((candidate) => (
                    <Cell
                      key={candidate.generation}
                      fill={
                        candidate.generation === result.recommendation.generation
                          ? '#F59E0B'
                          : '#20D6C2'
                      }
                      fillOpacity={
                        candidate.generation === result.recommendation.generation
                          ? 1
                          : 0.82
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </article>
      </div>

      <article className="panel">
        <header className="panel__header">
          <h2>Model evidence &amp; posterior probability</h2>
          <p>
            Log evidence and posterior probabilities are shown as returned by the backend.
            Bayes factors are not recomputed in the interface.
          </p>
        </header>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th scope="col">Model hypothesis</th>
                <th scope="col" className="is-numeric">
                  Log evidence
                </th>
                <th scope="col" className="is-numeric">
                  Posterior P(M | y)
                </th>
                <th scope="col" className="is-numeric">
                  Rank
                </th>
              </tr>
            </thead>
            <tbody>
              {posteriorData.map((entry, index) => (
                <tr key={entry.hypothesis} className={index === 0 ? 'is-leading' : ''}>
                  <th scope="row">
                    {entry.name} ({entry.code})
                  </th>
                  <td className="is-numeric mono">
                    {entry.log_evidence.toFixed(6)}
                  </td>
                  <td className="is-numeric mono">{entry.posterior.toFixed(6)}</td>
                  <td className="is-numeric mono">#{index + 1}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </article>

      <section className="interpretation" aria-labelledby="interpretation-heading">
        <header className="section-heading">
          <h2 id="interpretation-heading">Scientific interpretation</h2>
          <p>
            Model uncertainty, warnings, and run provenance for the current surveillance
            evaluation.
          </p>
        </header>

        <div className="interpretation-grid">
          <article className="panel interpretation-card">
            <header>
              <h3>Model uncertainty &amp; warnings</h3>
              <Icon name="warning" className="icon icon--amber" />
            </header>
            {result.warnings.length > 0 ? (
              <ul className="interpretation-list">
                {result.warnings.map((warning) => (
                  <li key={warning}>{warning}</li>
                ))}
              </ul>
            ) : (
              <p>No warnings were returned by the backend for this run.</p>
            )}
            {hasRecommendationTie && (
              <p className="interpretation-card__footer">
                Tie or near-tie flags are active for the recommended sampling time.
              </p>
            )}
          </article>

          <article className="panel interpretation-card">
            <header>
              <h3>Configuration &amp; run metadata</h3>
              <Icon name="terminal" className="icon icon--cyan" />
            </header>
            <dl className="metadata-list">
              <div>
                <dt>Generating model</dt>
                <dd>{HYPOTHESIS_BY_VALUE[result.generating_model].name}</dd>
              </div>
              <div>
                <dt>Pop. / initial</dt>
                <dd className="mono">
                  N={result.input.population_size}, i0={result.input.initial_copies}
                </dd>
              </div>
              <div>
                <dt>Observed / seed</dt>
                <dd className="mono">
                  {result.observations.length} pts / {result.run_metadata.seed}
                </dd>
              </div>
              <div>
                <dt>Model version</dt>
                <dd className="mono">{result.run_metadata.model_version}</dd>
              </div>
              <div>
                <dt>Code version</dt>
                <dd className="mono">{result.run_metadata.code_version}</dd>
              </div>
              <div>
                <dt>Created</dt>
                <dd className="mono">{result.run_metadata.created_at}</dd>
              </div>
            </dl>

            <details className="metadata-details">
              <summary>Parameter grids &amp; numerical notes</summary>
              <dl className="metadata-list">
                <div>
                  <dt>Selection grid</dt>
                  <dd className="mono">{result.parameter_grids.selection.join(', ')}</dd>
                </div>
                <div>
                  <dt>Mutation grid (u, v)</dt>
                  <dd className="mono">
                    {result.parameter_grids.mutation
                      .map((pair) => `(${pair.join(', ')})`)
                      .join('; ')}
                  </dd>
                </div>
                <div>
                  <dt>Migration grid (m, q)</dt>
                  <dd className="mono">
                    {result.parameter_grids.migration
                      .map((pair) => `(${pair.join(', ')})`)
                      .join('; ')}
                  </dd>
                </div>
                <div>
                  <dt>Drift prior</dt>
                  <dd className="mono">
                    Model family prior{' '}
                    {result.parameter_grids.model_family_prior.drift}
                  </dd>
                </div>
                <div>
                  <dt>Within-family priors</dt>
                  <dd className="mono">{result.parameter_grids.within_family_prior}</dd>
                </div>
                <div>
                  <dt>EIG tolerance note</dt>
                  <dd className="mono">{result.eig_tolerances.numerical_note}</dd>
                </div>
              </dl>
            </details>

            <div className="interpretation-card__footer">
              <button
                type="button"
                className="button button--secondary button--full"
                onClick={onEditConfig}
              >
                <Icon name="edit" />
                Edit configuration
              </button>
            </div>
          </article>
        </div>
      </section>

      <details
        className="methodology-details"
        data-testid="methodology-details"
      >
        <summary>
          <Icon name="factCheck" className="icon icon--teal" />
          <span className="methodology-details__summary-copy">
            <span className="methodology-details__title">
              Methodology &amp; Limitations
            </span>
            <span className="methodology-details__hint">
              Scientific scope, assumptions, and validation status
            </span>
          </span>
        </summary>
        <div className="methodology-details__body">
          <div>
            <h3>Scope &amp; validation status</h3>
            <p className="limitation-note">
              Current scope: this demonstration uses simulated observations and has not
              yet been validated on real bacterial genomic datasets. Model outputs are
              conditional on the configured hypotheses, priors, observation model, and
              parameter grids.
            </p>
          </div>
          {scientificAssumptions.length > 0 && (
            <div>
              <h3>Assumptions recorded for this run</h3>
              <ul className="interpretation-list">
                {scientificAssumptions.map((assumption) => (
                  <li key={assumption}>{assumption}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </details>
    </div>
  )
}

interface PosteriorDatum extends ModelComparisonEntry {
  code: string
  name: string
  shortName: string
  shortLabel: string
  color: string
}

function mapPosteriorEntry(
  entry: ModelComparisonEntry,
  index: number,
): PosteriorDatum {
  const meta = HYPOTHESIS_BY_VALUE[entry.hypothesis]
  return {
    ...entry,
    code: meta.code,
    name: meta.name,
    shortName: meta.shortName,
    shortLabel: `${meta.code} · ${meta.shortName}`,
    color: BAR_COLORS[index] ?? '#64748B',
  }
}

function buildPosteriorReading(
  leading?: PosteriorDatum,
  runnerUp?: PosteriorDatum,
) {
  if (!leading) {
    return {
      label: 'No comparison',
      text: 'The backend did not return model-comparison entries for this run.',
    }
  }

  if (!runnerUp) {
    return {
      label: 'Single model',
      text: `${leading.name} (${leading.code}) is the only returned model with a posterior probability of ${formatProbability(leading.posterior)}.`,
    }
  }

  const gap = Math.max(0, leading.posterior - runnerUp.posterior)
  const lead = `${leading.name} (${leading.code}) has the strongest posterior support at ${formatProbability(leading.posterior)}, followed by ${runnerUp.name} (${runnerUp.code}) at ${formatProbability(runnerUp.posterior)}.`

  if (gap < 0.05) {
    return {
      label: 'Closely balanced',
      text: `${lead} Their posterior probabilities differ by only ${formatProbability(gap)}, so the available observations do not clearly distinguish the two leading hypotheses.`,
    }
  }

  if (leading.posterior < 0.5) {
    return {
      label: 'No majority',
      text: `${lead} No hypothesis holds a majority of the posterior mass; the leading margin is ${formatProbability(gap)}, so the evidence does not strongly isolate one mechanism.`,
    }
  }

  if (leading.posterior >= 0.8) {
    return {
      label: 'Concentrated support',
      text: `${lead} The leading model holds ${(leading.posterior * 100).toFixed(1)}% of the posterior mass, ahead by ${formatProbability(gap)}.`,
    }
  }

  return {
    label: 'Leading support',
    text: `${lead} The leading model is ahead by ${formatProbability(gap)} posterior probability, though multiple hypotheses retain support.`,
  }
}

function buildEigReading(result: DemoAnalysis, hasRecommendationTie: boolean) {
  const candidateCount = result.eig_candidates.length
  const sampleText =
    result.input.future_sample_size === null
      ? 'using the default future sample size'
      : `for a future sample of n = ${result.input.future_sample_size}`
  const base = `Generation ${result.recommendation.generation} is the most informative of ${candidateCount} configured candidate sampling times according to expected information gain, with an estimated ${result.recommendation.eig.toFixed(6)} bits ${sampleText}.`
  const tieText = hasRecommendationTie
    ? ' The backend flags this maximum as a tie or near-tie, so the choice is not decisive under the configured tolerance.'
    : ''
  const negativeText =
    result.recommendation.eig < 0
      ? ' The finite Monte Carlo estimate is negative; EIG is returned unclamped, so this reflects estimator noise rather than negative information.'
      : ''

  return `${base}${tieText}${negativeText}`
}

function buildGenerationTicks(maxGeneration: number) {
  if (maxGeneration <= 0) {
    return [0]
  }

  const stride =
    maxGeneration <= 20 ? 5 : maxGeneration <= 60 ? 10 : 20
  const ticks: number[] = []

  for (let generation = 0; generation <= maxGeneration; generation += stride) {
    ticks.push(generation)
  }

  if (ticks[ticks.length - 1] !== maxGeneration) {
    ticks.push(maxGeneration)
  }

  return ticks
}

function formatProbability(value: number) {
  return value.toFixed(3)
}
