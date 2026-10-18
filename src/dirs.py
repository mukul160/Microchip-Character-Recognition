"""Directory layout helpers.

The folders below are created on demand so that running any entry point from a
fresh checkout behaves identically to running it after previous runs, and so the
project structure survives being copied or zipped.

Nothing here writes results: it only creates the empty destination folders.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def ensure_project_dirs(
    models_dir: str | Path = "models",
    results_dir: str | Path = "results",
) -> dict[str, Path]:
    """Create the model/result subfolders and return them as resolved paths."""
    models = Path(models_dir)
    results = Path(results_dir)
    paths = {
        "models": models,
        "results": results,
        "experiments": results / "experiments",
        "figures": results / "figures",
        "chip_inference": results / "chip_inference",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths
