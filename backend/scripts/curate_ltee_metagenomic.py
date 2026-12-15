"""Curate a grouped dataset from the Dryad LTEE metagenomic archive.

For a focal gene, each LTEE population contributes the allele with the highest
observed read count, and its AC/DP values over time become focal counts and sample
sizes. The first adequately covered timepoint with a detectable allele is stored as that
group's baseline; later timepoints become likelihood observations.

The archive is large and is not committed. The curated output is small and reproducible
from the archive with this command.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

DATASET_ID = "ltee-pykf-metagenomic"
ARCHIVE_DIR = "DRYAD-LTEE-purifying-selection-v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_FILE = "DRYAD-LTEE-purifying-selection-v1.zip"
DRYAD_DOI = "10.5061/dryad.kprr4xh2z"
DRYAD_VERSION = "v2 (published 2020-09-02)"
ARCHIVE_SHA256 = "ae626075dfedf6bb5f269dae28d63560e14b7017d660a9059bfea12256355c85"
SOURCE_NOTE = (
    "Maddamsetti R., Grant N.A. (2020) Divergent evolution of mutation rates and biases "
    "in the long-term evolution experiment with Escherichia coli. Genome Biology and "
    "Evolution, doi:10.1093/gbe/evaa178"
)


@dataclass(frozen=True, slots=True)
class Timepoint:
    generation: int
    allele_count: int
    depth: int


@dataclass(frozen=True, slots=True)
class GroupTrajectory:
    group: str
    position: str
    allele: str
    annotation: str
    baseline: Timepoint
    observations: tuple[Timepoint, ...]


def _number(value: str | None) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _integral(value: float) -> int | None:
    rounded = round(value)
    return int(rounded) if math.isclose(value, rounded, abs_tol=1e-6) else None


def _parse_timepoints(row: dict[str, str], ac_columns: list[str]) -> list[Timepoint]:
    timepoints: list[Timepoint] = []
    for column in ac_columns:
        generation = int(column.split(":", 1)[1])
        raw_ac = row.get(column, "").strip()
        raw_dp = row.get("DP:" + str(generation), "").strip()
        if not raw_ac or not raw_dp:
            continue
        try:
            ac = float(raw_ac)
            dp = float(raw_dp)
        except ValueError:
            continue
        allele_count = _integral(ac)
        depth = _integral(dp)
        if allele_count is None or depth is None or depth <= 0:
            continue
        timepoints.append(
            Timepoint(
                generation=generation,
                allele_count=min(allele_count, depth),
                depth=depth,
            )
        )
    return sorted(timepoints, key=lambda timepoint: timepoint.generation)


def _best_row(path: Path, gene: str) -> tuple[dict[str, str], list[str]]:
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle)
        fields = [name.strip() for name in reader.fieldnames or ()]
        ac_columns = [name for name in fields if name.startswith("AC:")]
        best: tuple[float, tuple[str, str], dict[str, str]] | None = None
        for raw in reader:
            row = {key.strip(): value for key, value in raw.items() if key is not None}
            if row.get("Gene", "").strip() != gene:
                continue
            values = [_number(row.get(column)) for column in ac_columns]
            candidate = (
                max(values, default=0.0),
                (row.get("Position", ""), row.get("Allele", "")),
                row,
            )
            if best is None or candidate[:2] > best[:2]:
                best = candidate
    if best is None:
        raise SystemExit(f"gene {gene!r} not found in {path.name}")
    return best[2], ac_columns


def _trajectory(path: Path, gene: str, args: argparse.Namespace) -> GroupTrajectory | None:
    row, ac_columns = _best_row(path, gene)
    timepoints = [
        timepoint
        for timepoint in _parse_timepoints(row, ac_columns)
        if timepoint.depth >= args.min_depth
    ]
    baseline_index = next(
        (
            index
            for index, timepoint in enumerate(timepoints)
            if timepoint.allele_count >= args.baseline_min_allele_count
        ),
        None,
    )
    if baseline_index is None:
        return None
    baseline = timepoints[baseline_index]
    observations = tuple(timepoints[baseline_index + 1 :][: args.max_observations])
    if len(observations) < args.min_observations:
        return None
    return GroupTrajectory(
        group=path.name.split("_", 1)[0],
        position=row.get("Position", ""),
        allele=row.get("Allele", ""),
        annotation=row.get("Annotation", ""),
        baseline=baseline,
        observations=observations,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _provenance(trajectories: list[GroupTrajectory], args: argparse.Namespace) -> str:
    lines = [
        "# LTEE metagenomic time-course dataset provenance",
        "",
        f"- Dataset: `{DATASET_ID}`",
        "- Provenance: `real`",
        "- Organism: Escherichia coli (haploid; `M = N` convention per AGENTS.md)",
        f"- Source: Dryad archive `{ARCHIVE_FILE}`, doi:{DRYAD_DOI}, {DRYAD_VERSION}",
        f"- Archive SHA-256: `{ARCHIVE_SHA256}`",
        f"- Citation: {SOURCE_NOTE}",
        "- License: CC0-1.0 (Dryad record)",
        f"- Access date: {datetime.now(UTC).date().isoformat()}",
        f"- Focal gene: `{args.gene}`",
        "",
        "## Sampling structure",
        "",
        "Each group is one LTEE population time course (group labels `m1`-`m6`, `p1`-`p6`",
        "exactly as used by the source archive's `population_samples.csv`). The source",
        "provides metagenomic allele counts (AC) and sequencing depth (DP) at a sequence of",
        "LTEE generations. The focal allele per group is the variant in the focal gene with",
        "the highest observed AC. `focal_count` is AC and `sample_size` is DP at that",
        "position.",
        "",
        "Per group:",
        "",
        "| group | position | allele | annotation | baseline gen (AC/DP) | observations |",
        "|-------|----------|--------|------------|----------------------|--------------|",
    ]
    for trajectory in trajectories:
        lines.append(
            f"| {trajectory.group} | {trajectory.position} | {trajectory.allele} | "
            f"{trajectory.annotation} | {trajectory.baseline.generation} "
            f"({trajectory.baseline.allele_count}/{trajectory.baseline.depth}) | "
            f"{len(trajectory.observations)} |"
        )
    lines += [
        "",
        "## Preprocessing",
        "",
        f"- Timepoints with DP below {args.min_depth} were dropped.",
        "- Only timepoints with integral AC and DP were retained.",
        f"- A group's baseline is its first retained timepoint with AC >= "
        f"{args.baseline_min_allele_count}; it is treated as a known point mass and is not",
        "  reused as a likelihood observation.",
        f"- Up to {args.max_observations} post-baseline timepoints per group; groups with "
        f"fewer than {args.min_observations} were dropped.",
        "- `initial_copies` for analysis is each group's baseline frequency scaled to the",
        f"  modeled allele-copy count `M = {args.m}`, and is stored in `group_baselines`.",
        "",
        "## Known limitations",
        "",
        "- DP is sequencing depth, not population size; `M` is a computational modeling",
        "  choice, not the LTEE census or effective size (~10^7 cells per population).",
        "- The 12 populations descend from one ancestor and share history; treating them as",
        "  conditionally independent replicates given shared parameters is an approximation.",
        "- Metagenomic allele counts carry mapping and coverage biases that the binomial",
        "  observation model does not represent.",
        "- The four mechanisms are confounded in these data; results are exploratory and",
        "  are not biological validation or surveillance guidance.",
        "- Group labels are the source archive's codes; this dataset makes no claim about",
        "  which named LTEE population each code corresponds to.",
        "",
        "This is real data. Results of Bayesian inference and expected information gain are",
        "conditional on the modeled population size, baselines, and sampling model.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=REPO_ROOT / "data" / "raw" / ARCHIVE_DIR
    )
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "data" / "raw" / DATASET_ID
    )
    parser.add_argument("--gene", default="pykF")
    parser.add_argument("--m", type=int, default=100)
    parser.add_argument("--min-depth", type=int, default=20)
    parser.add_argument("--baseline-min-allele-count", type=int, default=2)
    parser.add_argument("--max-observations", type=int, default=20)
    parser.add_argument("--min-observations", type=int, default=3)
    args = parser.parse_args()

    data_files = args.archive / "LTEE-metagenomic-repo" / "data_files"
    if not data_files.is_dir():
        raise SystemExit(f"archive not found at {args.archive}")

    trajectories = [
        trajectory
        for path in sorted(data_files.glob("*_annotated_timecourse.txt"))
        if (trajectory := _trajectory(path, args.gene, args)) is not None
    ]
    if len(trajectories) < 3:
        raise SystemExit(f"only {len(trajectories)} usable groups; refusing to curate")

    args.output.mkdir(parents=True, exist_ok=True)
    observations_path = args.output / "observations.csv"
    with observations_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["generation", "focal_count", "sample_size", "group"])
        for trajectory in trajectories:
            for timepoint in trajectory.observations:
                writer.writerow(
                    [
                        timepoint.generation,
                        timepoint.allele_count,
                        timepoint.depth,
                        trajectory.group,
                    ]
                )

    baselines = {
        trajectory.group: {
            "generation": trajectory.baseline.generation,
            "focal_count": trajectory.baseline.allele_count,
            "sample_size": trajectory.baseline.depth,
        }
        for trajectory in trajectories
    }
    scaled = [
        round(baseline["focal_count"] / baseline["sample_size"] * args.m)
        for baseline in baselines.values()
    ]
    last_generation = max(
        timepoint.generation
        for trajectory in trajectories
        for timepoint in trajectory.observations
    )
    future = sorted(
        {
            generation
            for path in sorted(data_files.glob("*_annotated_timecourse.txt"))
            for generation in [
                int(column.split(":", 1)[1])
                for column in (
                    line.strip()
                    for line in path.open(encoding="utf-8", errors="replace").readline().split(",")
                )
                if column.strip().startswith("AC:")
            ]
            if generation > last_generation
        }
    )[:3]

    metadata = {
        "dataset_id": DATASET_ID,
        "name": f"LTEE metagenomic time courses, focal gene {args.gene}",
        "description": (
            f"Per-population metagenomic allele counts for {args.gene} across LTEE "
            f"populations, curated from the Dryad archive doi:{DRYAD_DOI}."
        ),
        "provenance": "real",
        "organism": "Escherichia coli",
        "ploidy": "haploid",
        "population_size": args.m,
        "initial_copies": int(statistics.median(scaled)),
        "group_baselines": baselines,
        "generation_unit": "LTEE generation",
        "observations_file": "observations.csv",
        "candidate_generations": future,
        "source": f"Dryad doi:{DRYAD_DOI}, {DRYAD_VERSION}; {SOURCE_NOTE}",
        "license": "CC0-1.0",
        "version": "Dryad v2",
        "access_date": datetime.now(UTC).date().isoformat(),
        "seed": None,
        "checksums": {"observations.csv": _sha256(observations_path)},
        "notes": [
            "Real data: exploratory results are conditional on modeled M, per-group "
            "baselines, and the binomial sampling approximation.",
            "M = population_size = 100 is a computational modeling choice; the LTEE "
            "populations contain ~10^7 cells.",
            "Group labels are the source archive's codes (m1-m6, p1-p6); no mapping to "
            "named LTEE populations is asserted.",
            "Populations share an ancestor, so conditional-independence across groups is "
            "an approximation.",
        ],
        "regeneration_command": (
            "cd backend && uv run python scripts/curate_ltee_metagenomic.py "
            f"--gene {args.gene} --m {args.m}"
        ),
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output / "PROVENANCE.md").write_text(
        _provenance(trajectories, args), encoding="utf-8"
    )
    print(
        f"Wrote {args.output} with {len(trajectories)} groups, "
        f"{sum(len(t.observations) for t in trajectories)} observations, "
        f"candidates {future}"
    )


if __name__ == "__main__":
    main()
