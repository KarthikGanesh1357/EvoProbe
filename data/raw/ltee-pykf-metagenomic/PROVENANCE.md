# LTEE metagenomic time-course dataset provenance

- Dataset: `ltee-pykf-metagenomic`
- Provenance: `real`
- Organism: Escherichia coli (haploid; `M = N` convention per AGENTS.md)
- Source: Dryad archive `DRYAD-LTEE-purifying-selection-v1.zip`, doi:10.5061/dryad.kprr4xh2z, v2 (published 2020-09-02)
- Archive SHA-256: `ae626075dfedf6bb5f269dae28d63560e14b7017d660a9059bfea12256355c85`
- Citation: Maddamsetti R., Grant N.A. (2020) Divergent evolution of mutation rates and biases in the long-term evolution experiment with Escherichia coli. Genome Biology and Evolution, doi:10.1093/gbe/evaa178
- License: CC0-1.0 (Dryad record)
- Access date: 2026-12-14
- Focal gene: `pykF`

## Sampling structure

Each group is one LTEE population time course (group labels `m1`-`m6`, `p1`-`p6`
exactly as used by the source archive's `population_samples.csv`). The source
provides metagenomic allele counts (AC) and sequencing depth (DP) at a sequence of
LTEE generations. The focal allele per group is the variant in the focal gene with
the highest observed AC. `focal_count` is AC and `sample_size` is DP at that
position.

Per group:

| group | position | allele | annotation | baseline gen (AC/DP) | observations |
|-------|----------|--------|------------|----------------------|--------------|
| m1 | 1733649 |  MOB_1733649_1733650_IS150_-1 |  sv | 5000 (182/182) | 20 |
| m2 | 1733754 |  A->T |  missense | 500 (2/28) | 20 |
| m3 | 1733141 |  MOB_1733141_1733143_IS150_-1 |  sv | 1000 (65/69) | 20 |
| m4 | 1734349 |  C->T |  missense | 500 (31/32) | 20 |
| m5 | 1734007 |  A->G |  missense | 34500 (4/38) | 20 |
| m6 | 1733865 |  G->A |  missense | 500 (14/41) | 20 |
| p1 | 1733865 |  G->T |  missense | 1000 (2/41) | 20 |
| p2 | 1734106 |  G->C |  missense | 500 (21/27) | 20 |
| p3 | 1733173 |  C->A |  missense | 1500 (23/24) | 20 |
| p4 | 1733446 |  indel;-1 |  indel | 500 (92/138) | 20 |
| p5 | 1733865 |  G->T |  missense | 1000 (2/22) | 20 |
| p6 | 1733172 |  C->A |  missense | 500 (94/103) | 20 |

## Preprocessing

- Timepoints with DP below 20 were dropped.
- Only timepoints with integral AC and DP were retained.
- A group's baseline is its first retained timepoint with AC >= 2; it is treated as a known point mass and is not
  reused as a likelihood observation.
- Up to 20 post-baseline timepoints per group; groups with fewer than 3 were dropped.
- `initial_copies` for analysis is each group's baseline frequency scaled to the
  modeled allele-copy count `M = 100`, and is stored in `group_baselines`.

## Known limitations

- DP is sequencing depth, not population size; `M` is a computational modeling
  choice, not the LTEE census or effective size (~10^7 cells per population).
- The 12 populations descend from one ancestor and share history; treating them as
  conditionally independent replicates given shared parameters is an approximation.
- Metagenomic allele counts carry mapping and coverage biases that the binomial
  observation model does not represent.
- The four mechanisms are confounded in these data; results are exploratory and
  are not biological validation or surveillance guidance.
- Group labels are the source archive's codes; this dataset makes no claim about
  which named LTEE population each code corresponds to.

This is real data. Results of Bayesian inference and expected information gain are
conditional on the modeled population size, baselines, and sampling model.
