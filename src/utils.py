"""Shared JSON file helpers used by the query and filtering pipelines."""

import json
from pathlib import Path
import math

def _sanitize_json(obj):
    match obj:
        case float() if not math.isfinite(obj):
            return None
        case dict():
            return {k: _sanitize_json(v) for k, v in obj.items()}
        case list():
            return [_sanitize_json(v) for v in obj]
        case _:
            return obj

def load_json(path):
    """Load and return JSON data from *path*."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(metadata, path, update=True):
    """Write metadata as a JSON list, optionally appending to existing data.

    A pre-existing single JSON object is treated as a one-item list. Invalid
    existing JSON is replaced, matching the query scripts' previous behavior.
    """
    path = Path(path)
    results = []

    if update and path.exists():
        try:
            results = load_json(path)
            if not isinstance(results, list):
                results = [results]
        except json.JSONDecodeError:
            results = []

    if isinstance(metadata, list):
        results.extend(metadata)
    else:
        results.append(metadata)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_sanitize_json(results), handle, indent=2)

def load_cif(cif_dir, mpid):
    cif_path = os.path.join(cif_dir, f"{mpid}.cif")
    return Structure.from_file(cif_path)