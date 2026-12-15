"""Tool surface available to the research agent.

Only the EvoProbe MCP service functions are exposed: the agent can read datasets and run
inference, never execute code or touch the filesystem.
"""

from __future__ import annotations

from collections.abc import Mapping

from evoprobe.mcp import service


class AgentToolError(ValueError):
    """The model requested an unknown tool or invalid arguments."""


TOOL_SPECS: tuple[dict[str, object], ...] = (
    {
        "type": "function",
        "function": {
            "name": "list_datasets",
            "description": (
                "List curated EvoProbe datasets with provenance and shape metadata."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_dataset",
            "description": (
                "Return one dataset's metadata, per-group baselines, and observations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_id": {"type": "string", "description": "Registered dataset id"}
                },
                "required": ["dataset_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_dataset_families",
            "description": (
                "Compare drift, selection, mutation and migration families with "
                "identifiability diagnostics. Returns posterior probabilities and warnings."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_id": {"type": "string"},
                    "scale": {
                        "type": "string",
                        "enum": ["raw", "diffusion"],
                        "description": "Parameter units; defaults to raw.",
                    },
                    "allele_copy_count": {
                        "type": "integer",
                        "description": "Optional explicit M override.",
                    },
                },
                "required": ["dataset_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recommend_next_sampling",
            "description": (
                "Recommend the candidate generation with maximum expected information "
                "gain for a flat dataset."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_id": {"type": "string"},
                    "sample_size": {
                        "type": "integer",
                        "description": "Future sample size; defaults to the last observed.",
                    },
                },
                "required": ["dataset_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_combined_mechanisms",
            "description": (
                "Posterior over combined mutation/migration/selection "
                "parameterizations for a flat dataset."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset_id": {"type": "string"},
                    "allele_copy_count": {"type": "integer"},
                },
                "required": ["dataset_id"],
            },
        },
    },
)


def _require_keys(arguments: Mapping[str, object], allowed: set[str]) -> None:
    unknown = set(arguments) - allowed
    if unknown:
        raise AgentToolError(f"unexpected arguments: {sorted(unknown)}")


def _string(arguments: Mapping[str, object], name: str, *, default: str | None = None) -> str:
    value = arguments.get(name, default)
    if not isinstance(value, str) or not value:
        raise AgentToolError(f"{name} must be a non-empty string")
    return value


def _optional_int(arguments: Mapping[str, object], name: str) -> int | None:
    value = arguments.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise AgentToolError(f"{name} must be an integer")
    return value


PREVIEW_OBSERVATIONS = 5
TOP_PARAMETERIZATIONS = 2


def _compact_dataset(detail: dict[str, object]) -> dict[str, object]:
    """Keep dataset context small enough for low-TPM models."""
    observations = detail.get("observations")
    if not isinstance(observations, list):
        return detail
    preview = observations[:PREVIEW_OBSERVATIONS] + observations[-PREVIEW_OBSERVATIONS:]
    return {
        **detail,
        "observations": preview,
        "observations_note": (
            f"{len(observations)} observations total; showing the first and last "
            f"{PREVIEW_OBSERVATIONS}. Use aggregate fields (counts, groups, "
            f"baselines) instead of raw rows."
        ),
    }


def _compact_analysis(result: dict[str, object]) -> dict[str, object]:
    """Keep the posterior summary but trim per-family parameter detail."""
    comparison = result.get("comparison")
    if not isinstance(comparison, list):
        return result
    compact: list[object] = []
    for entry in comparison:
        if not isinstance(entry, dict):
            compact.append(entry)
            continue
        entries = entry.get("parameter_posteriors")
        top: list[object] = []
        if isinstance(entries, list):
            top = sorted(
                entries,
                key=lambda item: float(item.get("posterior", 0.0))
                if isinstance(item, dict)
                else 0.0,
                reverse=True,
            )[:TOP_PARAMETERIZATIONS]
        compact.append(
            {
                **entry,
                "parameter_posteriors": top,
                "parameter_posteriors_note": (
                    f"top {TOP_PARAMETERIZATIONS} parameterizations shown"
                ),
            }
        )
    return {**result, "comparison": compact}


def dispatch_tool(name: str, arguments: Mapping[str, object]) -> object:
    """Execute one tool call and return its JSON-serializable result."""
    match name:
        case "list_datasets":
            _require_keys(arguments, set())
            return service.list_datasets()
        case "get_dataset":
            _require_keys(arguments, {"dataset_id"})
            return _compact_dataset(service.get_dataset(_string(arguments, "dataset_id")))
        case "analyze_dataset_families":
            _require_keys(arguments, {"dataset_id", "scale", "allele_copy_count"})
            return _compact_analysis(
                service.analyze_dataset_families(
                    _string(arguments, "dataset_id"),
                    scale=_string(arguments, "scale", default="raw"),
                    allele_copy_count=_optional_int(arguments, "allele_copy_count"),
                )
            )
        case "recommend_next_sampling":
            _require_keys(arguments, {"dataset_id", "sample_size"})
            return service.recommend_next_sampling(
                _string(arguments, "dataset_id"),
                sample_size=_optional_int(arguments, "sample_size"),
            )
        case "analyze_combined_mechanisms":
            _require_keys(arguments, {"dataset_id", "allele_copy_count"})
            return service.analyze_combined_mechanisms(
                _string(arguments, "dataset_id"),
                allele_copy_count=_optional_int(arguments, "allele_copy_count"),
            )
        case _:
            raise AgentToolError(f"unknown tool: {name}")
