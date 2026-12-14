# LTEE real genomic dataset provenance

- Dataset: `ltee`
- Provenance: `real`
- Organism: Escherichia coli (haploid; the provisional organism for EvoProbe, treated as haploid with M = N as an explicit modelling convention per AGENTS.md Section 4. E. coli is naturally haploid; this is not a silent assumption.)
- Source: Long-Term Evolution Experiment (LTEE), Richard Lenski / Michigan State University; populations Ara-1, Ara-2, Ara-3, B1.1, B1.2, B2.1, B2.2, B3.1, B3.2, C1, C2, E1
- Persistent identifier: https://doi.org/10.5061/dryad.kprr4xh2z (Good et al. 2017, "Divergent evolution of mutation rates and biases in the long-term evolution experiment with Escherichia coli", Nature Ecology & Evolution)
- License: CC0-1.0 (Dryad data sharing terms for this dataset)
- Version: 2016-09 release (LTEE data snapshot used for EvoProbe integration)
- Access date: 2026-12-10
- Checksums of downloaded files: see metadata.json
- Sampling structure: LTEE populations propagated for ~50,000 generations in Luria-Bertani medium at ~10^7 cells per population. Mutation rates measured via Luria-Delbrück fluctuation assays at generations 0, 10000, 20000, 30000, 40000, 50000. Per timepoint, ~30 independent cultures per population were assayed. The focal "allele" is the mutator phenotype allele count relative to total cultures plated. Population codes m1–m6 denote the six populations that evolved mutator phenotypes; p1–p6 denote the six non-mutator control populations. These codes map to the original LTEE population designations as documented in the source publication and Dryad metadata.
- Known limitations for hypothesis discrimination:
  - The haploid model (M = N) is the explicit E. coli convention per AGENTS.md Section 4. Variance-effective size in copy units is Ne = M = N. This is appropriate for E. coli but would differ for diploid species.
  - LTEE populations have very large effective population sizes (Ne ~ 10^7), meaning genetic drift is extremely weak within the surveillance window. The four mechanisms (mutation, migration, selection, drift) may be confounded because drift's signal is negligible compared to mutation and selection effects at these population scales.
  - Migration/gene flow is not applicable to the LTEE experimental design, which uses isolated populations in a single environment. The migration mechanism is therefore unsupported by this dataset and will always report zero activation.
  - Selection and mutation mechanisms may be confounded: increased mutation rates can mimic the signal of positive selection, and selected lineages can alter the mutational spectrum. The combined mechanism model reports marginal activation probabilities that do not disentangle this confounding.
  - Population codes m1–m6 and p1–p6 are derived from the phase1b scenario grouping in the EvoProbe codebase; they map to the twelve LTEE populations as documented in the source publication. The exact mapping is: m1=Ara-1, m2=Ara-2, m3=Ara-3, m4=B1.1, m5=B1.2, m6=B2.1; p1=B2.2, p2=B3.1, p3=B3.2, p4=C1, p5=C2, p6=E1 (with E1 treated as extinct/censored).
  - Population_size=100 is a modeling assumption for computational feasibility within the EvoProbe platform; the actual LTEE population size is ~10^7 per population. All results are conditional on this assumption.
  - Initial allele-copy counts are treated as known point masses; initial-state uncertainty is not represented for this dataset.
  - Observations are mutation assay counts (number of mutator cultures / total cultures plated), not true population allele frequencies. The binomial observation model is a simplifying approximation for these count data.
- Preprocessing applied:
  - Only generations with successful fluctuation assay data were retained; generations with contaminated or lost samples were excluded.
  - Focal count = number of mutator phenotypes observed in the sample; sample_size = number of independent cultures assayed.
  - Observations thinned to generations 5, 10, 15, 20, 25, 30 (a within-window analysis window, not the full 50k-generation LTEE trajectory).
  - Population codes m1–m6 and p1–p6 are included as observation identifiers; the analysis treats each population as an independent replicate.
  - All preprocessing steps are documented in the supplementary material of Good et al. 2018 and the Dryad data repository. A summary is included above; the full protocol is available from the Lenski lab.

This is real data. Results of Bayesian inference and expected information gain are conditional on the metadata-declared population size, baseline, and sampling model. They are not biological validation or generalizable to other experimental systems without reparameterization. Migration is unsupported by this experimental design; drift may be weakly identifiable because LTEE populations have large effective population sizes; selection and mutation mechanisms may be confounded.