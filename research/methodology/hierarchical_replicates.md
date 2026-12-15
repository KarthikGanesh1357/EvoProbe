# Hierarchical comparison across replicate groups

Status: implemented in `backend/src/evoprobe/inference/hierarchical.py`; awaiting
verified per-replicate data.

## 1. Question

When several replicate populations evolve under the same design (e.g. the 12 LTEE
populations), do they jointly support a mechanism better than any single series, when the
mechanism and its parameters are shared but each replicate has its own latent trajectory?

## 2. Model

Observations carry an optional `group` column. For family `H` and parameterization
`theta`, groups `g` are conditionally independent given the shared `(H, theta)`:

```text
p(D | H, theta) = product_g p(D_g | H, theta)
log p(D | H, theta) = sum_g log p(D_g | H, theta)
```

Each group is filtered separately from the same declared initial copy count and initial
generation. Family evidence, within-family weights, and family posteriors are then
assembled exactly as in the flat comparison.

## 3. Assumptions

1. Replicates share the family and parameterization (complete pooling of parameters).
2. Each group has an independent latent trajectory and independent observations.
3. The same initial copy count and initial generation apply to every group.
4. Each group's generations are strictly increasing; generations may repeat across
   groups.
5. Binomial observation model as in the flat analysis.

## 4. Limitations

- Complete pooling ignores between-replicate parameter variation; partial pooling is not
  yet implemented.
- Per-group initial states are not represented.
- Sharing one initial copy count across groups is a simplification that must be
  justified per dataset.
- The same identifiability limits apply, and hierarchical evidence is only as good as
  the groups' independence and metadata.

## 5. Data status (verified 2026-12-14)

- The committed `data/raw/ltee/observations.csv` is a single aggregated series with no
  per-population rows, so hierarchical inference cannot run on it as-is.
- The Dryad record at the DOI cited in `data/raw/ltee/PROVENANCE.md` describes
  **Maddamsetti & Grant 2020** (*GBE*, v2, published 2020-09-02, CC0), not "Good et al.
  2017, version 2016-09" as recorded in the provenance file. This discrepancy needs
  resolution before the data can be treated as verified.
- Anonymous download of the Dryad archive was refused (HTTP 401/403) from the analysis
  environment, so the per-population counts could not be re-curated or cross-checked.

Until a verified per-replicate source is curated, hierarchical results are limited to
synthetic grouped validation.

## 6. What would invalidate use

- Treating replicate groups as independent when they share samples or history.
- Using a shared initial state that contradicts the recorded baselines.
- Claiming increased evidence from duplicated or non-independent groups.
