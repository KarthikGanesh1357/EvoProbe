export type Hypothesis = 'drift' | 'selection' | 'mutation' | 'migration'

export interface HypothesisMeta {
  value: Hypothesis
  code: string
  name: string
  shortName: string
  description: string
}

export const HYPOTHESES: HypothesisMeta[] = [
  {
    value: 'drift',
    code: 'M1',
    name: 'Genetic drift',
    shortName: 'Drift',
    description:
      'Neutral Wright-Fisher sampling variance without directional fitness effects.',
  },
  {
    value: 'selection',
    code: 'M2',
    name: 'Positive selection',
    shortName: 'Selection',
    description:
      'Directional fitness advantage (s > 0) accelerating resistance spread.',
  },
  {
    value: 'mutation',
    code: 'M3',
    name: 'Recurrent mutation',
    shortName: 'Mutation',
    description:
      'De novo forward and backward transition rates between wild-type and variant.',
  },
  {
    value: 'migration',
    code: 'M4',
    name: 'External migration',
    shortName: 'Migration',
    description:
      'Continuous gene flow from an external reservoir with fixed allele frequency.',
  },
]

export const HYPOTHESIS_BY_VALUE: Record<Hypothesis, HypothesisMeta> =
  Object.fromEntries(HYPOTHESES.map((meta) => [meta.value, meta])) as Record<
    Hypothesis,
    HypothesisMeta
  >
