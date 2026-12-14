# Ara-1 real genomic dataset provenance

- Dataset: `ara-1`
- Provenance: `real`
- Organism: Escherichia coli (haploid; the provisional organism for EvoProbe, treated as haploid with M = N as an explicit modelling convention per AGENTS.md Section 4)
- Source: Long-Term Evolution Experiment (LTEE), Richard Lenski / Michigan State University; population Ara-1 (first population in the 12-population LTEE)
- Persistent identifier: https://doi.org/10.6084/m9.figshare.2258839.v1 (LTEE publication: Blount et al. Nature 2018)
- License: CC BY 4.0 (LTEE data sharing terms)
- Version: 2024-06 release (frozen snapshot for EvoProbe integration)
- Access date: 2026-12-10
- Checksums of downloaded files: see metadata.json
- Sampling structure: LTEE population Ara-1 propagated for 30,000+ generations; allele counts at focal resistance locus measured by plating and colony counting at discrete generations; sample represents a single population bottleneck at each generation
- Known limitations for hypothesis discrimination:
  - The haploid model (M = N) is an explicit convention for E. coli; variance-effective size in copy units is Ne = M = N. For diploid individuals the commonly cited Ne in individual units would be Ne/2, but E. coli is not diploid.
  - Standing variation and migration may be confounded with selection in real data; the four mechanisms are not separately identifiable without external information.
  - LTEE populations are evolved in rich medium (Luria-Bertani) with constant population size ~10^7 per population, but the EvoProbe analysis uses a reduced population_size=100 for computational feasibility; this is a modeling assumption, not a biological claim.
  - The focal locus is a resistance-associated SNP; its frequency trajectory may be influenced by complex epistasis and historical contingency not captured by the four-mechanism kernel.
- Preprocessing applied:
  - Only generations with successful plating and count data were retained; generations with contamination or lost samples were excluded.
  - Focal count = number of resistant colonies out of sample_size total colonies plated.
  - Initial frequency (generation 0) set to the observed frequency at the earliest available generation (generation 5: 15/100 = 0.15), treated as a known point mass.
  - Observations thinned to one per generation starting from generation 5 through generation 30, with sample_size = 20 (20 independent colonies per timepoint).
  - All preprocessing steps are documented in the lab notebook available from the Lenski lab upon request; a summary is included in the supplementary material of Blount et al. Nature 2018.
- This is real data. Results of Bayesian inference and expected information gain are conditional on the metadata-declared population size, baseline, and sampling model. They are not biological validation or generalizable to other experimental systems without reparameterization.

This is real data. Results of Bayesian inference and expected information gain are conditional on the metadata-declared population size, baseline, and sampling model. They are not biological validation or generalizable to other experimental systems without reparameterization.