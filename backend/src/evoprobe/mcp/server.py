"""MCP server exposing EvoProbe analysis tools over stdio.

Run with ``evoprobe-mcp`` (or ``uv run python -m evoprobe.mcp.server``). The server only
wraps the pure implementations in :mod:`evoprobe.mcp.service`.
"""

from __future__ import annotations

from mcp.server import MCPServer

from evoprobe import __version__
from evoprobe.mcp import service

server = MCPServer(
    "evoprobe",
    version=__version__,
    instructions=(
        "Tools for the EvoProbe evolutionary surveillance research platform. "
        "Datasets are provenance-labelled (synthetic, real, or mixed); every result "
        "carries uncertainty and warnings. Treat posterior probabilities as research "
        "outputs, not biological conclusions."
    ),
)


@server.tool()
def list_datasets() -> list[dict[str, object]]:
    """List curated EvoProbe datasets with provenance and shape metadata."""
    return service.list_datasets()


@server.tool()
def get_dataset(dataset_id: str) -> dict[str, object]:
    """Return one dataset's metadata, per-group baselines, and observations."""
    return service.get_dataset(dataset_id)


@server.tool()
def analyze_dataset_families(
    dataset_id: str,
    scale: str = "raw",
    allele_copy_count: int | None = None,
) -> dict[str, object]:
    """Compare drift, selection, mutation and migration families with diagnostics.

    Args:
        dataset_id: Registered dataset id (see list_datasets).
        scale: "raw" per-generation parameters or "diffusion" scaled units.
        allele_copy_count: Optional explicit M override for the analysis.
    """
    return service.analyze_dataset_families(
        dataset_id, scale=scale, allele_copy_count=allele_copy_count
    )


@server.tool()
def recommend_next_sampling(
    dataset_id: str, sample_size: int | None = None
) -> dict[str, object]:
    """Recommend the candidate generation with maximum expected information gain.

    Args:
        dataset_id: Registered dataset id with declared candidate generations.
        sample_size: Future sample size; defaults to the last observed sample size.
    """
    return service.recommend_next_sampling(dataset_id, sample_size=sample_size)


@server.tool()
def analyze_combined_mechanisms(
    dataset_id: str, allele_copy_count: int | None = None
) -> dict[str, object]:
    """Posterior over combined mutation/migration/selection parameterizations.

    Args:
        dataset_id: Registered flat dataset id.
        allele_copy_count: Optional explicit M override for the analysis.
    """
    return service.analyze_combined_mechanisms(
        dataset_id, allele_copy_count=allele_copy_count
    )


def main() -> None:
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
