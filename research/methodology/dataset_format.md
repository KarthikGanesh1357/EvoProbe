# Canonical dataset format

Status: implemented in `backend/src/evoprobe/data/`.

## Analytical question

Every analysis starts from one question: at a set of sampling times, how many copies of
a focal allele were observed out of how many assayed? Real surveillance data and
synthetic simulations answer it with the same three numbers, so both are stored in one
format and the rest of the system never branches on where the data came from.

## On-disk layout

```text
data/<partition>/<dataset_id>/
├── metadata.json          # required: declared context, provenance, checksums
├── observations.csv       # required: generation,focal_count,sample_size[,group]
├── PROVENANCE.md          # required for real data: source, license, limitations
└── ground_truth.json      # required for synthetic data, forbidden for real data
```

`partition` is `raw` for measured data (provenance `real` or `mixed`) or `synthetic`
for simulated data. `dataset_id` must match `^[a-z0-9][a-z0-9_-]{0,63}$` and equal the
directory name.

## Observation model

Each CSV row is one sampling event:

| column | meaning |
|--------|---------|
| `generation` | non-negative sampling time, strictly increasing per group |
| `focal_count` | sampled copies carrying the focal allele |
| `sample_size` | total copies assayed, strictly positive |
| `group` | optional replicate identifier (default `all`) |

`focal_count <= sample_size`. Within a dataset, observations are either all ungrouped or
all assigned to named groups; a grouped dataset may repeat generations across groups but
not within one group.

## Metadata contract

`metadata.json` is validated by `DatasetMetadata` (`extra="forbid"`). It carries, at
minimum, `dataset_id`, `name`, `provenance`, and `population_size`. It must also
declare `ploidy` explicitly, so the allele-copy count `M = population_size * ploidy`
is never silently assumed. `checksums` must include the observations file.

Optional fields record the analysis-window baseline, candidate future sampling times,
source/license/version/access date, a seed, notes, and the regeneration command.

## Integrity rules

1. Every file named in `checksums` is hashed with SHA-256 on load; any mismatch or
   missing file is an error.
2. Checksum keys and `observations_file` are plain file names inside the dataset
   directory; path traversal is rejected at parse time.
3. A synthetic dataset without `ground_truth.json` is an error, and a non-synthetic
   dataset carrying one is an error.
4. `ground_truth.json` records the true generating hypothesis, true parameters, seed,
   full config, and versions. It is for scoring inference only and is never an input to
   inference.
5. Invalid dataset directories appear as warnings in a registry listing rather than
   silently disappearing or aborting the scan.

## Assumptions

1. Allele-copy counts are the unit of observation (haploid convention `M = N` for
   *E. coli*; diploid `M = 2N` supported by the schema but not by the current
   inference MVP).
2. Sampling times are on one monotone scale (`generation_unit`).
3. Files are UTF-8; the CSV header is exactly `generation,focal_count,sample_size`.

## Limitations and failure modes

- A checksum guarantees file integrity, not scientific validity. Curated provenance
  documents the latter.
- The binomial sampling approximation ignores sequencing error, coverage bias, and
  population structure; datasets recording these concerns must state them in
  `PROVENANCE.md`.
- `population_size` in metadata may be a computational modeling assumption rather than
  a measured quantity; real datasets must say so explicitly.
- Metadata is trusted for declared context (population size, ploidy). Nothing in this
  layer verifies those against the raw source.

## What invalidates use of a dataset

- Unverifiable checksum or missing provenance for real data.
- Observations that are not counts-within-sample or not strictly time-ordered.
- Ground truth leaking into an inference input.
- Presenting a synthetic demonstration as biological evidence.
